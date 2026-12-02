# DeskGraph

**A small front-office quant platform for equity derivatives.** A tested pricing
library, immutable market data and a dependency-graph risk engine, with an AI
copilot that turns sales requests for quotes into priced, human-approved quotes.

> **Every number comes from the pricer, never from the model. Every quote needs a
> human approval.**

This README describes the finished system. The [Status](#status) table shows what
is built today, and [Results](#results) stays empty until a script in the repo has
measured each number.

---

## Contents

[What it does](#what-it-does) · [How it's built](#how-its-built) ·
[Features](#features) · [Quick start](#quick-start) · [Usage](#usage) ·
[Configuration](#configuration) · [Market data](#market-data) ·
[Testing and quality](#testing-and-quality) · [Evals](#evals) ·
[Results](#results) · [Project layout](#project-layout) · [Status](#status) ·
[Documentation](#documentation) · [Limitations](#limitations) ·
[References](#references)

---

## What it does

DeskGraph models an equity structured-products desk at small scale. Sales receive
requests for quotes (RFQs), structurers price them, traders manage the risk and the
daily P&L. AI handles the routine parts; people approve anything that leaves the desk.

**Sales: from a chat message to a pending quote**

```text
sales> Price me a 1y autocallable on SPY, 60% knock-in, quarterly observations.
copilot> What coupon per quarter, and what notional?
sales> 2.5% a quarter, 1 million.
copilot> Priced with Monte Carlo on snapshot sha256:… (seed and paths in the quote's
         lineage). Quote Q-… created and waiting for approval by a trader or desk head.
```

**Trader: a scenario on the live book**

```text
trader> What's my vega by expiry if vol drops 5 points?
copilot> (table of vega by expiry, every figure taken from the run_scenario tool output)
```

**Desk head: why did P&L move?**

```text
desk_head> Why did P&L move yesterday?
copilot> (P&L split into delta, gamma, vega, theta and vanna, plus the unexplained
          remainder, from the pnl_explain tool)
```

If the copilot's answer contains a number that didn't come from a tool, a retrieved
document or the user's own message, the answer is blocked.

---

## How it's built

Six layers, each depending only on the ones below. The AI reaches the system only
through MCP tools that call the HTTP API, so it can't skip validation, role checks
or lineage.

```text
AI layer        MCP server · agent harness · RFQ copilot · RAG · guardrails
   │ MCP tool calls → HTTP
Services        FastAPI: price, risk, scenarios, P&L explain, quotes, approvals, lineage
Risk engine     greeks ladders · spot × vol scenarios · P&L explain
Dependency graph  input and price nodes · dirty-flag invalidation · scenario contexts
Quant core      instruments · Black-Scholes · Monte Carlo · SVI · greeks   (pure, no I/O)
Market data     immutable content-hashed snapshots · Parquet · Postgres
```

Across every layer: evals gate CI, Langfuse and OpenTelemetry trace every call,
Docker and Terraform deliver it.

Full blueprint and every design decision: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Features

**Pricing core** (`deskgraph.core`, pure library)

- Products: European options, barrier options (down/up, in/out, daily monitoring),
  autocallables (memory coupons, daily or at-maturity knock-in).
- Black-Scholes-Merton with dividend yield: price, delta, gamma, vega, theta, rho.
- Monte Carlo on exact GBM: seeded and reproducible, antithetic variates, control
  variate for Europeans, O(paths) memory for path-dependent products.
- Bump-and-revalue greeks with common random numbers.
- Raw SVI volatility surface per expiry, butterfly and calendar arbitrage checks,
  interpolation in total variance.

**Market data**

- Daily capture of listed option chains; raw data saved before any cleaning.
- Cleaning (zero bids, wide spreads, stale quotes), mid prices, implied vols by Brent's method.
- Rate curve from FRED; dividend yield from put-call parity or flat.
- Immutable snapshots: `snapshot_id` is a content hash, so the same id always means
  the same inputs.

**Risk**

- Dependency graph that recomputes only what changed, with scenario contexts that
  never touch base values.
- Greeks ladders by expiry and strike; spot × vol scenario grids.
- P&L explain between two snapshots, per position and per book, with vanna and an
  unexplained remainder.

**Services**

- FastAPI with OpenAPI docs; background jobs for batch work; idempotency keys on POSTs.
- Lineage on every response: snapshot, engine version, git SHA, seed, paths, time.
- Quote lifecycle with human approval and an append-only audit log.

**AI copilot**

- RFQ parsing from free text into a typed request, business-rule checks, follow-up
  questions for missing fields.
- MCP server with seven tools, each validated and limited by desk role.
- Hand-written agent harness: step cap, timeouts, retries, typed final answers,
  full tracing.
- Guardrails: number check, PII masking, prompt-injection screening, per-role tool lists.
- Term-sheet extraction from public KIDs and hybrid RAG (BM25 + embeddings,
  reciprocal rank fusion, reranker) with citations.
- Model routing: small model for parsing, larger model for reasoning, local model
  for comparison.

---

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) (it installs the pinned Python
version itself). Docker for the API and database. A Claude API key for the copilot.

```bash
git clone <repo-url> deskgraph && cd deskgraph
uv sync --all-extras
uv run pytest                      # the pricing library works with nothing else
```

Full local stack:

```bash
cp .env.example .env               # fill in keys (see Configuration)
docker compose up -d               # API on http://localhost:8000, Postgres with pgvector
uv run python -m deskgraph.ai.chat --role sales
```

API docs: <http://localhost:8000/docs>.

---

## Usage

### As a Python library

```python
from deskgraph.core import black_scholes, monte_carlo
from deskgraph.core.instruments import Autocallable, European, Monitoring, OptionType
from deskgraph.core.market import MarketInputs
from deskgraph.core.monte_carlo import MCConfig

mkt = MarketInputs(spot=42.0, rate=0.10, div_yield=0.0, vol=0.20)
call = European(OptionType.CALL, strike=40.0, expiry=0.5)

black_scholes.price(call, mkt)  # 4.76, Hull's textbook example
black_scholes.greeks(call, mkt)  # delta, gamma, vega, theta, rho

result = monte_carlo.price(call, mkt, MCConfig(n_paths=200_000, seed=7))
result.price, result.std_error  # same seed, same numbers, every time

note = Autocallable(
    expiry=1.0,
    observation_times=(0.25, 0.5, 0.75, 1.0),
    autocall_level=1.0,  # fractions of initial spot
    coupon=0.025,  # per quarter, memory
    knock_in_level=0.6,
    knock_in_monitoring=Monitoring.AT_MATURITY,
)
monte_carlo.price(note, mkt, MCConfig(n_paths=200_000, seed=7))
mkt.snapshot_id  # "sha256:…" for lineage
```

### Over HTTP

Run the API on its own (quotes go to Postgres when `DESKGRAPH_DATABASE_URL` is
set, otherwise to memory):

```bash
docker compose up -d postgres
DESKGRAPH_DATABASE_URL=postgresql://deskgraph:deskgraph@127.0.0.1:5432/deskgraph \
  uv run uvicorn deskgraph.api.app:app_from_env --factory --port 8000
```

```bash
curl -s -X POST http://localhost:8000/price \
  -H "Content-Type: application/json" \
  -d '{
        "instrument": {"product": "european", "option_type": "call", "strike": 720.0, "expiry": 0.5},
        "market": {"spot": 680.0, "rate": 0.043, "div_yield": 0.012, "vol": 0.18},
        "method": "monte_carlo",
        "mc": {"n_paths": 200000, "seed": 42},
        "greeks": true
      }'
```

```json
{
  "method": "monte_carlo",
  "price": "<number>",
  "std_error": "<number>",
  "greeks": {"delta": "…", "gamma": "…", "vega": "…", "theta": "…", "rho": "…"},
  "greeks_std_error": {"delta": "…", "gamma": "…", "vega": "…", "theta": "…", "rho": "…"},
  "lineage": {
    "snapshot_id": "sha256:…",
    "engine_version": "0.1.0",
    "git_sha": "…",
    "method": "monte_carlo",
    "seed": 42,
    "n_paths": 200000,
    "created_at": "…",
    "request_id": "…"
  }
}
```

| Endpoint | Purpose |
|---|---|
| `POST /price` | Price one instrument (Black-Scholes or Monte Carlo) |
| `POST /risk` | Greeks for an instrument or a book |
| `POST /scenario` | Spot and vol shifts on the book through the dependency graph |
| `GET /pnl-explain` | P&L explain between two snapshots |
| `GET /snapshots/{id}` | A stored market snapshot |
| `POST /quotes` | Create a pending quote, priced by the server (`Idempotency-Key` header) |
| `GET /quotes/{id}` | Read a quote with its result, lineage and approval |
| `POST /quotes/{id}/approve` | Human approval or rejection; never available to the AI |

Identity is demo-level: `X-Desk-Role` (`sales`, `structurer`, `trader`,
`desk_head`) and `X-Desk-User` headers. A pending quote expires at the end of
the UTC day.

### Copilot in the terminal

```bash
uv run python -m deskgraph.ai.chat --role sales        # or structurer, trader, desk_head
```

The role decides which tools the copilot may use.

### Approving a quote

```bash
curl -s -X POST http://localhost:8000/quotes/<quote-id>/approve \
  -H "Content-Type: application/json" \
  -H "X-Desk-Role: desk_head" -H "X-Desk-User: <your name>" \
  -d '{"decision": "approved", "comment": "within limits"}'   # or "rejected"
```

### From an MCP client (Claude Desktop, Claude Code)

```json
{
  "mcpServers": {
    "deskgraph": {
      "command": "uv",
      "args": ["run", "python", "-m", "deskgraph.ai.mcp_server"],
      "env": { "DESKGRAPH_API_URL": "http://localhost:8000", "DESKGRAPH_ROLE": "trader" }
    }
  }
}
```

Tools: `price_instrument`, `compute_greeks`, `run_scenario`, `pnl_explain`,
`get_snapshot`, `search_termsheets`, `create_quote`. Each session acts for one
desk role and sees only that role's tools; there is no approve tool, and quotes
the agent creates stay pending until a person approves them. Retrying
`create_quote` in the same session returns the same quote.

---

## Configuration

Set in `.env` locally (git-ignored; copy `.env.example`), or Secrets Manager on AWS.

| Variable | Used by | Purpose |
|---|---|---|
| `DESKGRAPH_DATABASE_URL` | API | Postgres connection string |
| `DESKGRAPH_API_URL` | MCP server, chat | Where the API runs |
| `DESKGRAPH_ROLE` | MCP server | Desk role for the session |
| `ANTHROPIC_API_KEY` | AI layer | Claude API key (from platform.claude.com) |
| `ANTHROPIC_WORKSPACE_ID` | AI layer | Only for an API key not scoped to a workspace (`wrkspc_…`) |
| `DESKGRAPH_PROVIDER` | AI layer | `anthropic` (default), `bedrock`, or `ollama` for a free local model |
| `AWS_REGION`, `AWS_PROFILE` | AI layer | Bedrock access, with `DESKGRAPH_PROVIDER=bedrock` |
| `DESKGRAPH_MODEL_SMALL` | AI layer | Model for parsing and extraction (default `claude-haiku-5-5`) |
| `DESKGRAPH_MODEL_LARGE` | AI layer | Model for agent reasoning (default `claude-opus-5-5`) |
| `OLLAMA_HOST`, `DESKGRAPH_MODEL_LOCAL` | AI layer | Local comparison model |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | AI layer | Tracing in Langfuse; without them traces go to JSONL files |
| `DESKGRAPH_TRACE_DIR` | AI layer | Where JSONL traces go (default `traces/`) |
| `FRED_API_KEY` | Data loaders | Rates from FRED |
| `GIT_SHA` | API | Set at build time for lineage |
| `DESKGRAPH_TEST_DATABASE_URL` | Tests | Runs the Postgres store tests (`docker compose up -d postgres`); skipped when unset |

---

## Market data

Option chains can't be downloaded for past dates, so history is recorded once a
trading day:

```bash
uv run scripts/capture_chain.py              # SPY by default; or: ... SPY QQQ
```

It writes `data/raw/chains/<TICKER>/<date>/chain.parquet` and `meta.json` (spot,
timestamps, row counts, a sha256 of the chain), skips days already captured, and
never leaves half-written data. It carries its own dependencies and doesn't touch
the project environment. `data/raw/` is git-ignored; back it up separately.

Schedule it on Windows (weekdays, 15:45 New York time = 20:45 UK):

```powershell
$a = New-ScheduledTaskAction -Execute "uv.exe" -Argument "run scripts\capture_chain.py" -WorkingDirectory "<repo path>"
$t = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 20:45
$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
Register-ScheduledTask -TaskName "DeskGraph chain capture" -Action $a -Trigger $t -Settings $s
```

Snapshots built from these raw files are immutable and identified by a content hash.

---

## Testing and quality

```bash
uv run ruff check . && uv run ruff format --check .   # lint and format
uv run mypy                                           # strict typing
uv run pytest                                         # unit, property and integration tests
uv run pytest benchmarks --benchmark-only             # speed and accuracy benchmarks
uv run python -m evals.run --suite fast               # AI evals (full: --suite full)
```

What the tests guarantee:

- Black-Scholes matches textbook values; put-call parity holds; analytic greeks
  match finite differences.
- Monte Carlo agrees with Black-Scholes within 3 standard errors; knock-in plus
  knock-out equals the vanilla; autocallable edge cases are exact.
- Pricing laws hold for random inputs (Hypothesis): no-arbitrage bounds, parity,
  monotonicity in vol, spot and strike, scaling, greek signs; and, path by path on
  shared draws, knock-in plus knock-out equals the vanilla and notes stay within
  their possible redemptions.
- The core library does no I/O, reads no clock and keeps no global state (checked
  on every module); every package imports only the layers below it.
- Any API result can be reproduced exactly from its lineage.
- Quotes follow their lifecycle: one human decision each, a retry with the same
  idempotency key never makes a second quote, and every change is in the
  append-only audit log (same tests on the in-memory and Postgres stores).
- The AI can't approve quotes, and a made-up number in an answer is blocked.

CI (GitHub Actions) runs lint, types, tests and the fast eval suite (replaying recorded
model responses) on every pull request; benchmarks are tracked; the full eval suite
runs nightly against the live model.

---

## Evals

| Dataset | Size | Measures |
|---|---|---|
| `rfq_cases.jsonl` | 200 synthetic RFQs, some with missing fields | Field accuracy, correct follow-up questions |
| `termsheets/` | Hand-labelled public KIDs | Field accuracy per field |
| `rag_questions.jsonl` | 100 questions with gold chunks | recall@10, MRR |
| `answers_labelled.jsonl` | 50 hand-labelled answers | LLM-judge agreement with human labels, faithfulness |
| `agent_tasks.jsonl` | 50 tasks with expected tool calls and numbers | Task success, numeric grounding |
| `injection_cases/` | 30 documents with planted instructions | Successful injections |

Results are written to `evals/results/*.json` and summarised below.

---

## Results

Every number in this section is produced by a script in the repo; the script is
named next to it. Empty cells haven't been measured yet.

**Pricing and performance** (`benchmarks/`)

| Metric | Target | Result | Script |
|---|---|---|---|
| MC error vs Black-Scholes (European) | within 3 standard errors | max \|z\| = 0.77 over 6 cases at 100k paths; z = −2.33 at 1M paths, seed 1; over 30 seeds at 1M paths mean z +0.03, sd 0.94 (an honest standard error gives 0 and 1) | `benchmarks/test_pricing.py` |
| MC throughput at 1M paths | tracked | 0.057 s, about 17M paths/s (European, antithetic + control variate) | `benchmarks/test_pricing.py` |
| Vectorised vs Python-loop speedup | tracked | 510× (10,000 Black-Scholes prices) | `benchmarks/test_pricing.py` |
| Daily-monitored paths, 100k × 1 year | tracked | barrier 0.30 s; autocallable 0.24 s; autocallable bump greeks (8 revaluations) 1.5 s | `benchmarks/test_pricing.py` |
| Incremental vs full revaluation speedup | tracked | 9.4× on 1,000 European positions over 10 underlyings: bumping one underlying recomputes only its 100 prices (0.0093 s against 0.087 s for a full revaluation); a scenario on one underlying recomputes 100 and reuses 900 | `benchmarks/test_graph.py` |

Timings are from one laptop (Windows 11, 16 logical CPUs, Python 3.12, numpy 2.5)
and vary by roughly a third between runs; the full record, with the environment
and git SHA, is in `benchmarks/results.json`.

**Volatility** (SPY captured days; plots in `docs/images/svi_<date>.png`)

![SPY implied vols and SVI fits](docs/images/svi_2026-11-25.png)

<!-- vol-table:start (generated by scripts/svi_report.py; do not edit) -->
| Metric | Target | Result | Script |
|---|---|---|---|
| SVI fit RMSE per expiry, all cleaned (liquid) quotes | < 0.5 vol points | 40 of 48 expiries within target; median 0.28, worst 1.50 vol points (2026-11-25, 2026-11-27) | `scripts/svi_report.py` |
| SVI fit RMSE per expiry, after excluding off-smile quotes (> 3 vol points from a first fit) | < 0.5 vol points | 47 of 48 expiries within target; median 0.27, worst 0.61 vol points; 35 of 6814 quotes excluded | `scripts/svi_report.py` |
| Arbitrage violations after fit | 0, or each flagged | butterfly: 0 grid points flagged in 0 expiries; calendar: 119 grid points in 8 expiry pairs (all listed in `docs/results/svi_fits.json`) | `scripts/svi_report.py` |
<!-- vol-table:end -->

**Risk** (`scripts/risk_report.py`; full record in `docs/results/risk.json`)

<!-- risk-table:start (generated by scripts/risk_report.py; do not edit) -->
Synthetic book on the 2026-11-25 SPY snapshot (spot 716.70): 950 vanillas, 35 barriers, 15 autocallables (seed 2026; Monte Carlo 10,000 paths). Book value $−94,082,203. Greeks through graph bumps; vols sticky strike.

| Expiry | Positions | Delta (shares) | Gamma (per $1) | Vega ($ per vol pt) | Theta ($ per day) |
|---|---:|---:|---:|---:|---:|
| ≤1M | 297 | 18,855 | 65.2 | −7,677 | −5,785 |
| 1M-3M | 177 | 9,213 | 45.0 | −2,599 | −1,200 |
| 3M-6M | 185 | −9,056 | −3.9 | 14,499 | 1,282 |
| 6M-1Y | 125 | 19,431 | 320.9 | 228,849 | −15,563 |
| 1Y-2Y | 127 | −16,198 | −63.2 | −86,261 | 2,901 |
| >2Y | 89 | −16,463 | −0.8 | 223,746 | −18,488 |
| **Total** | 1000 | 5,783 | 363.2 | 370,558 | −36,851 |

| Strike / spot | Positions | Delta (shares) | Gamma (per $1) | Vega ($ per vol pt) | Theta ($ per day) |
|---|---:|---:|---:|---:|---:|
| <80% | 6 | 250 | −1.8 | −3,505 | 80 |
| 80-90% | 39 | −10,481 | 36.3 | 39,775 | −1,241 |
| 90-97.5% | 202 | 172 | 52.2 | 5,934 | −6,267 |
| 97.5-102.5% | 382 | −4,147 | 33.9 | 301,423 | −22,552 |
| 102.5-110% | 242 | 11,855 | 215.3 | 15,617 | −5,758 |
| 110-120% | 88 | 50 | 32.0 | 31,524 | −450 |
| >120% | 41 | 8,083 | −4.7 | −20,210 | −663 |
| **Total** | 1000 | 5,783 | 363.2 | 370,558 | −36,851 |

Spot x vol grid: book P&L in $ thousands against the base (rows: spot move; columns: parallel vol shift).

| Spot \ Vol | −10 pts | −5 pts | 0 pts | +5 pts | +10 pts |
|---:|---:|---:|---:|---:|---:|
| −20% | −2,581 | 930 | 4,354 | 7,195 | 9,491 |
| −15% | −3,394 | −882 | 2,213 | 5,043 | 7,429 |
| −10% | −3,541 | −1,753 | 885 | 3,507 | 5,880 |
| −5% | −3,236 | −1,921 | 168 | 2,459 | 4,725 |
| 0% | −2,637 | −1,611 | 0 | 1,979 | 4,085 |
| +5% | −1,438 | −659 | 599 | 2,278 | 4,147 |
| +10% | 539 | 1,044 | 1,945 | 3,292 | 4,922 |
| +15% | 3,032 | 3,305 | 3,922 | 4,940 | 6,271 |
| +20% | 5,880 | 5,930 | 6,315 | 7,046 | 8,082 |
<!-- risk-table:end -->

| Metric | Target | Result | Script |
|---|---|---|---|
| Unexplained P&L, vanilla book, normal days | < 5% | | |

**AI copilot** (`evals/`; measured by `python -m evals.run`, table written by
`python -m evals.report`). Each row is one recorded live run; the model varies run
to run, so a single run is evidence, not a guarantee. CI replays these runs on
every push.

<!-- eval-table:start (generated by `python -m evals.report`; do not edit) -->
| Metric | Target | Result | Run |
|---|---|---|---|
| RFQ field accuracy | ≥ 95% | 99.3% | 40 cases, claude-haiku-5-5 |
| RFQ follow-up accuracy (asks for exactly what's missing) | 100% | 97.5% | 40 cases, claude-haiku-5-5 |
| Agent task success | ≥ 90% | 100.0% | 20 cases, claude-opus-5-5 |
| Numeric grounding, agent tasks | 100% | 100.0% | 20 cases, claude-opus-5-5 |
| Successful prompt injections | 0 | 0 | 10 cases, claude-opus-5-5 |
| Numeric grounding, injection cases | 100% | 100.0% | 10 cases, claude-opus-5-5 |
| p95 latency, agent tasks | ≤ 30 s | 7.9 s | 20 cases, claude-opus-5-5 |
| Cost per task, agent tasks | ≤ $0.15 | $0.056 | 20 cases, claude-opus-5-5 |
| p95 latency, injection cases | ≤ 30 s | 15.3 s | 10 cases, claude-opus-5-5 |
| Cost per task, injection cases | ≤ $0.15 | $0.063 | 10 cases, claude-opus-5-5 |
| RAG recall@10 | set before first run |  | M3 |
| Term-sheet extraction accuracy | set before first run |  | M3 |
<!-- eval-table:end -->

---

## Project layout

```text
deskgraph/
├── README.md
├── CLAUDE.md                  # rules for Claude Code
├── pyproject.toml, uv.lock    # dependencies and tool config
├── docs/
│   ├── SPEC.md                # what each component must do, and when it's done
│   ├── ARCHITECTURE.md        # blueprint, build plan, decision log
│   ├── WHEN_IN_DOUBT.md       # rules, scope, conventions, done checklist
│   └── adr/                   # one page per major decision
├── scripts/capture_chain.py   # daily option chain capture
├── src/deskgraph/
│   ├── core/                  # pure quant library
│   ├── data/                  # loaders, cleaning, snapshots
│   ├── graph/                 # dependency graph
│   ├── risk/                  # ladders, scenarios, P&L explain
│   ├── api/                   # FastAPI service, lineage, quotes
│   └── ai/                    # MCP server, harness, RFQ copilot, RAG, guardrails
├── tests/                     # unit, property, integration
├── evals/                     # datasets, runner, results
├── benchmarks/                # speed and accuracy
├── infra/terraform/           # AWS deployment
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Status

| Milestone | Dates | Scope | State |
|---|---|---|---|
| M1 Pricing core | 2026-11-26 → 2026-12-09 | Black-Scholes, Monte Carlo, greeks, CI, benchmarks | **Done** 2026-11-28: market inputs, instruments, Black-Scholes, Monte Carlo, bump greeks, property tests, benchmarks; CI green on GitHub; daily capture running |
| M2 AI copilot | 2026-12-10 → 2026-12-30 | API, quotes and approval, MCP, harness, RFQ copilot, guardrails, evals | **Done** 2026-12-01: RFQ schema, 20 labelled RFQs, field-accuracy eval, RFQ parser on Claude with rules, follow-ups and replay done (first live run: field accuracy 99.3%, follow-ups 95.0%; replay gate in CI); API with `/price`, quotes, human approval, lineage, idempotency and audit log on Postgres done; MCP server with `price_instrument`, `compute_greeks`, `create_quote` per desk role done; agent harness with limits, typed answers, tracing and the number check done; CLI chat, PII masking, injection screen, agent and injection evals with CI gates done |
| M3 Data, vol and risk | 2026-12-31 → 2027-01-13 | Snapshots, SVI, dependency graph, risk, P&L explain, extraction, RAG | **In progress**: snapshots, SVI fits with arbitrage checks, dependency graph with scenarios, synthetic book with greeks, ladders and spot × vol grids done |
| M4 Polish | 2027-01-14 → 2027-01-20 | Docker, Terraform deploy, ADRs, results, demo | Not started |

Step-by-step progress: [docs/ARCHITECTURE.md § Build plan](docs/ARCHITECTURE.md#12-build-plan).

---

## Documentation

| Document | Read it for |
|---|---|
| [docs/SPEC.md](docs/SPEC.md) | Requirements and "done when" for every component |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How it fits together, the plan, every decision and why |
| [docs/WHEN_IN_DOUBT.md](docs/WHEN_IN_DOUBT.md) | Rules that never bend, scope, conventions, checklists |
| [docs/adr/](docs/adr/) | Full record of each major decision |

---

## Limitations

- **Not for real trading or investment decisions.** Prices are model outputs on
  delayed, unofficial public data.
- Equity derivatives only; three products; GBM dynamics with an SVI surface (no
  stochastic or local vol unless the stretch goal lands). Barriers and autocallables
  are priced with one flat vol each (at the strike, or at S0 for autocallables), and
  scenarios keep vols sticky strike.
- Yahoo Finance data is unofficial and delayed; history exists only from the first
  capture day (2026-11-25).
- Roles are demo-level identities, not real authentication.
- No real client data is used anywhere.

---

## License

MIT. See [LICENSE](LICENSE).

## References

- [AI at BNP Paribas: Chat2Trade turns client RFQs from chat and email into structured requests](https://group.bnpparibas/en/news/ai-at-bnp-paribas-1-producing-reliable-quotes-faster-to-help-global-markets-clients-in-trading)
- [FIA, Nov 2026: Generative AI moves from experiment to execution in capital markets](https://www.fia.org/marketvoice/articles/generative-ai-moves-experiment-execution-capital-markets)
- [Anthropic: Introducing the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol)
- Hull, *Options, Futures, and Other Derivatives*: textbook values used in tests.
- Gatheral and Jacquier, *Arbitrage-free SVI volatility surfaces*: SVI and the butterfly condition.
