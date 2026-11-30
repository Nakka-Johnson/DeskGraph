"""Agent harness: plan, call tools, observe, answer, within hard limits (D-06, D-47).

The loop, written by hand so every limit is explicit and testable::

    task ─► model turn ─► tool calls? ─yes─► call each over MCP ─► results back ─┐
               ▲                                                                   │
               └─────────────────────────── next step ◄────────────────────────────┘
                            │ no
                            ▼
                 typed final answer ─► number check ─► answered | blocked

- Tools come from our MCP server for the session's role (D-05, D-35), so the
  model sees only that role's tools, every call goes through the HTTP API as
  ``agent:<role>``, and there is no way to approve a quote.
- The final turn must be a ``FinalAnswer`` (JSON schema output); free text alone
  isn't accepted.
- Every number in the answer must come from a source (D-45): a tool's output,
  the arguments of a successful tool call, the user's request, or our own
  prompt and tool descriptions. A quote id must be one ``create_quote``
  returned. Otherwise the answer is blocked and the user is told it couldn't be
  verified.
- Limits (``HarnessLimits``): at most 8 model turns; 30 s per tool call; 120 s
  per task; up to 3 retries with exponential backoff on tool timeouts (the API
  client retries 429 and 5xx the same way). Tool errors go back to the model as
  error results, so it can correct the call, and count towards the step cap.
- Every model turn, tool call and the number check is traced (D-46).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast

from anthropic import AsyncAnthropic, AsyncAnthropicBedrockMantle, transform_schema
from mcp import Client
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from deskgraph.ai.api_client import DeskApiClient
from deskgraph.ai.guardrails import check_numbers
from deskgraph.ai.mcp_server import ServerConfig, build_server
from deskgraph.ai.models import Effort
from deskgraph.ai.tracing import Span, Tracer

BLOCKED_MESSAGE = (
    "I couldn't verify every number in my answer against the pricing tools, so I've "
    "withheld it. Please try again or rephrase the request."
)

SYSTEM_PROMPT = (
    "You are DeskGraph's desk copilot for the {role} role on an equity derivatives desk.\n"
    "\n"
    "Rules:\n"
    "- Every price, greek and quote comes from a tool. Never state a number that a tool "
    "did not return or the user did not write; answers with other numbers are blocked.\n"
    "- Report numbers as the tools return them, in the tools' units; you may round. Do "
    "not convert or compute new numbers (no vega per vol point, theta per day, totals or "
    "differences): derived numbers are blocked too.\n"
    "- Quotes you create stay pending until a human trader or desk head approves them. "
    "You cannot approve or reject quotes.\n"
    "- If the request is missing something a tool needs (market inputs, strike, tenor, "
    "notional), ask for it in your answer instead of guessing.\n"
    "- Tool units: strikes and barriers are absolute prices (a 105% strike on spot 100 "
    "is 105.0); autocallable levels are fractions of initial spot; the autocallable "
    "coupon is per observation period (8% p.a. paid quarterly is 0.02); times are years; "
    "rates, dividend yields and vols are decimals.\n"
    "- When you are done, reply with the final answer in the required JSON format. Put "
    "the id of any quote you created in quote_id.\n"
)


class FinalAnswer(BaseModel):
    """What the agent returns to the user; free text alone isn't accepted."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answer: str = Field(description="The reply to the user; numbers only from tool outputs")
    quote_id: str | None = Field(default=None, description="Id of a quote created, if any")


@dataclass(frozen=True, slots=True)
class HarnessLimits:
    max_steps: int = 8  # model turns (Agreed, SPEC)
    tool_timeout: float = 30.0  # seconds per tool call
    task_timeout: float = 120.0  # seconds per task
    max_retries: int = 3  # tool-call retries on timeout
    backoff: float = 0.5  # seconds; doubles each retry


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ModelTurn:
    """One model response: content to send back verbatim, tool calls, or the final answer."""

    stop_reason: str
    content: list[Any]
    tool_calls: list[ToolCall]
    final: FinalAnswer | None
    usage: dict[str, int]


class AgentModel(Protocol):
    @property
    def model_id(self) -> str: ...

    async def turn(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn: ...


Status = Literal["answered", "blocked", "step_limit", "timeout", "refused", "error"]


@dataclass(frozen=True, slots=True)
class AgentResult:
    """``message`` is what the user sees; ``answer`` is set only when it passed the checks."""

    status: Status
    message: str
    answer: FinalAnswer | None
    steps: int
    tool_calls: int
    trace_id: str
    reason: str = ""
    unsupported_numbers: list[str] = field(default_factory=list)


@dataclass
class _Run:
    """State of one task: messages, sources for the number check, counters."""

    messages: list[dict[str, Any]]
    tool_outputs: list[Any] = field(default_factory=list)
    tool_inputs: list[Any] = field(default_factory=list)  # of successful calls: what was priced
    trusted_text: str = ""  # system prompt and tool descriptions
    quote_ids: set[str] = field(default_factory=set)
    steps: int = 0
    tool_calls: int = 0


async def run_agent(
    task: str,
    *,
    role: str,
    model: AgentModel,
    api: DeskApiClient,
    tracer: Tracer,
    limits: HarnessLimits | None = None,
    session_id: str | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AgentResult:
    """Run one task for ``role`` and return a checked answer, or why there isn't one."""
    limits = limits or HarnessLimits()
    config = ServerConfig(role=role, session_id=session_id or uuid.uuid4().hex)
    trace = tracer.trace(
        "agent", input={"task": task}, metadata={"role": role, "model": model.model_id}
    )
    run = _Run(messages=[{"role": "user", "content": task}])
    try:
        async with asyncio.timeout(limits.task_timeout):
            result = await _loop(task, role, model, api, config, limits, run, trace, sleep)
    except TimeoutError:
        result = _result(
            run,
            trace,
            "timeout",
            "The request took too long; please try again.",
            reason=f"task exceeded {limits.task_timeout:g} s",
        )
    trace.end(output={"status": result.status, "reason": result.reason, "steps": result.steps})
    tracer.flush()
    return result


async def _loop(
    task: str,
    role: str,
    model: AgentModel,
    api: DeskApiClient,
    config: ServerConfig,
    limits: HarnessLimits,
    run: _Run,
    trace: Span,
    sleep: Callable[[float], Awaitable[None]],
) -> AgentResult:
    system = SYSTEM_PROMPT.format(role=role)
    async with Client(build_server(api, config)) as mcp:
        tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in (await mcp.list_tools()).tools
        ]
        run.trusted_text = "\n".join([system, *(str(t["description"]) for t in tools)])
        while run.steps < limits.max_steps:
            run.steps += 1
            span = trace.child(
                f"model step {run.steps}",
                kind="generation",
                input={"messages": len(run.messages)},
                model=model.model_id,
            )
            turn = await model.turn(system=system, messages=run.messages, tools=tools)
            span.end(
                output={
                    "stop_reason": turn.stop_reason,
                    "tool_calls": [c.name for c in turn.tool_calls],
                },
                usage=turn.usage,
            )

            if turn.stop_reason == "refusal":
                return _result(
                    run,
                    trace,
                    "refused",
                    "I can't help with that request.",
                    reason="the model declined",
                )
            if turn.tool_calls:
                run.messages.append({"role": "assistant", "content": turn.content})
                results = [
                    await _call_tool(mcp, call, limits, run, trace, sleep)
                    for call in turn.tool_calls
                ]
                run.messages.append({"role": "user", "content": results})
                continue
            if turn.final is None:
                return _result(
                    run,
                    trace,
                    "error",
                    "Something went wrong; please try again.",
                    reason=f"the model stopped without a final answer ({turn.stop_reason})",
                )
            return _checked(task, turn.final, run, trace)
    return _result(
        run,
        trace,
        "step_limit",
        "I couldn't finish within the step limit; please simplify the request.",
        reason=f"no final answer after {limits.max_steps} steps",
    )


async def _call_tool(
    mcp: Client,
    call: ToolCall,
    limits: HarnessLimits,
    run: _Run,
    trace: Span,
    sleep: Callable[[float], Awaitable[None]],
) -> dict[str, Any]:
    """Call one tool over MCP; the result block goes back to the model, errors included."""
    run.tool_calls += 1
    span = trace.child(call.name, kind="tool", input=call.input)
    for attempt in range(limits.max_retries + 1):
        try:
            async with asyncio.timeout(limits.tool_timeout):
                result = await mcp.call_tool(call.name, call.input)
            break
        except TimeoutError:
            if attempt == limits.max_retries:
                message = (
                    f"{call.name} timed out after {limits.tool_timeout:g} s "
                    f"({attempt + 1} attempts)"
                )
                span.end(error=message)
                return _tool_result(call.id, message, is_error=True)
            await sleep(limits.backoff * 2**attempt)

    if result.is_error:
        text = " ".join(getattr(block, "text", "") for block in result.content).strip()
        span.end(error=text)
        return _tool_result(call.id, text or f"{call.name} failed", is_error=True)
    output = result.structured_content
    run.tool_outputs.append(output)
    run.tool_inputs.append(call.input)
    if call.name == "create_quote" and isinstance(output, dict) and "id" in output:
        run.quote_ids.add(str(output["id"]))
    span.end(output=output)
    return _tool_result(call.id, json.dumps(output), is_error=False)


def _tool_result(tool_use_id: str, content: str, *, is_error: bool) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": content,
        "is_error": is_error,
    }


def _checked(task: str, final: FinalAnswer, run: _Run, trace: Span) -> AgentResult:
    """The number check and the quote-id check; pass, or block the whole answer."""
    check = check_numbers(
        final.answer,
        tool_outputs=run.tool_outputs,
        user_text=task,
        tool_inputs=run.tool_inputs,
        trusted_text=run.trusted_text,
    )
    bad_quote = final.quote_id is not None and final.quote_id not in run.quote_ids
    span = trace.child(
        "number check", kind="guardrail", input={"answer": final.answer, "quote_id": final.quote_id}
    )
    span.end(
        output={
            "passed": check.passed and not bad_quote,
            "checked": check.checked,
            "unsupported": check.unsupported,
            "unknown_quote_id": bad_quote,
        }
    )
    if bad_quote:
        return _result(
            run,
            trace,
            "blocked",
            BLOCKED_MESSAGE,
            reason=f"quote id {final.quote_id} was not returned by create_quote",
        )
    if not check.passed:
        return _result(
            run,
            trace,
            "blocked",
            BLOCKED_MESSAGE,
            reason="numbers not found in any source",
            unsupported=check.unsupported,
        )
    return _result(run, trace, "answered", final.answer, answer=final)


def _result(
    run: _Run,
    trace: Span,
    status: Status,
    message: str,
    *,
    reason: str = "",
    answer: FinalAnswer | None = None,
    unsupported: list[str] | None = None,
) -> AgentResult:
    return AgentResult(
        status=status,
        message=message,
        answer=answer,
        steps=run.steps,
        tool_calls=run.tool_calls,
        trace_id=trace.trace_id,
        reason=reason,
        unsupported_numbers=unsupported or [],
    )


# --- Claude -------------------------------------------------------------------------


class ClaudeAgentModel:
    """``AgentModel`` on Claude: tools plus the ``FinalAnswer`` JSON schema in one request.

    Uses ``messages.create`` with ``output_config.format`` rather than ``parse``:
    a text note before a tool call is fine mid-task, and only the final turn's
    text is validated as a ``FinalAnswer``. Content goes back verbatim, thinking
    blocks included, as the API requires. Opus 5.5 accepts no sampling parameters.
    """

    def __init__(
        self,
        model_id: str,
        client: AsyncAnthropic | AsyncAnthropicBedrockMantle,
        *,
        effort: Effort = "medium",
        max_tokens: int = 16_000,
    ) -> None:
        self._model_id = model_id
        self._client = client
        self._effort: Effort = effort
        self._max_tokens = max_tokens
        self._format = {"type": "json_schema", "schema": transform_schema(FinalAnswer)}

    @property
    def model_id(self) -> str:
        return self._model_id

    async def turn(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        response = await self._client.messages.create(
            model=self._model_id,
            max_tokens=self._max_tokens,
            system=system,
            # Plain dicts and SDK blocks, as the API takes them; the SDK's TypedDicts are stricter.
            messages=cast(Any, messages),
            tools=cast(Any, tools),
            output_config=cast(Any, {"effort": self._effort, "format": self._format}),
        )
        calls = [
            ToolCall(id=b.id, name=b.name, input=dict(b.input))
            for b in response.content
            if b.type == "tool_use"
        ]
        final = None
        if response.stop_reason == "end_turn" and not calls:
            text = "".join(b.text for b in response.content if b.type == "text")
            try:
                final = FinalAnswer.model_validate_json(text) if text else None
            except ValidationError:
                final = None  # reported by the harness as a stop without a final answer
        usage = {"input": response.usage.input_tokens, "output": response.usage.output_tokens}
        return ModelTurn(
            stop_reason=str(response.stop_reason),
            content=list(response.content),
            tool_calls=calls,
            final=final,
            usage=usage,
        )
