# DeskGraph architecture and build plan

This is the blueprint. [SPEC.md](SPEC.md) says *what* each component must do and
when it's done; this document says *how* the pieces fit, *in what order* we build
them, and *what we decided and why*. For quick rules and conventions, see
[WHEN_IN_DOUBT.md](WHEN_IN_DOUBT.md).

Every decision here has a status:

- **Agreed**: confirmed by the project owner; build to it.
- **Proposed**: recommended but not yet confirmed; don't build anything hard to undo on it.
- **Open**: needs a decision before the work that depends on it starts.

Contents: [System context](#1-system-context) ·
[Layers](#2-layers-and-the-dependency-rule) ·
[Modules](#3-module-map) ·
[Domain model](#4-domain-model) ·
[Flows](#5-key-flows) ·
[Storage](#6-storage) ·
[Lineage](#7-lineage-and-reproducibility) ·
[AI layer](#8-ai-layer) ·
[Security](#9-trust-boundaries-and-security) ·
[Testing and CI](#10-testing-and-ci) ·
[Deployment](#11-deployment) ·
[Build plan](#12-build-plan) ·
[Decision log](#decision-log) ·
[Open questions](#open-questions-and-proposals) ·
[Risks](#risks)

---

## 1. System context

```
          People                                  External services
 ┌────────────────────────┐                ┌─────────────────────────────────┐
 │ Sales       (RFQs)     │                │ Yahoo Finance  option chains    │
 │ Structurer  (pricing)  │                │ FRED           rates            │
 │ Trader      (risk)     │──── CLI chat ──│ Claude API     Claude models    │
 │ Desk head   (P&L,      │     MCP        │ Ollama         local model      │
 │             approvals) │     HTTP API   │ Langfuse       traces           │
 └───────────┬────────────┘                │ Issuer sites   public KIDs      │
             │                             └───────────────┬─────────────────┘
             ▼                                             │
 ┌─────────────────────────────────────────────────────────▼──────────────┐
 │                               DeskGraph                                │
 │  AI layer → Services → Risk engine → Dependency graph → Quant core     │
 │                           ↑                                            │
 │                     Market data (snapshots, Parquet, Postgres)         │
 └────────────────────────────────────────────────────────────────────────┘
```

**Actors and what they may do** (Agreed, D-35):

| Role | Typical request | Can create quotes | Can approve quotes |
|---|---|---|---|
| `sales` | "Price me a 1y autocallable on SPY…" | Yes (pending) | No |
| `structurer` | "What coupon makes this par?" | Yes (pending) | No |
| `trader` | "Vega by expiry if vol drops 5 points?" | No | Yes |
| `desk_head` | "Why did P&L move yesterday?" | No | Yes |
| AI agent | Acts *for* one of the roles above, with that role's tool list | Yes (pending, via tool) | **Never** |

---

## 2. Layers and the dependency rule

Six layers. Each may import only from layers below it (**Agreed**, D-01). The AI
layer doesn't import the lower layers at all: it calls the HTTP API through MCP
tools (**Agreed**, D-05), so validation, role checks and lineage can't be bypassed.

```
 ┌───────────────────────────────────────────────┐
 │ ai/        MCP server, harness, RFQ copilot,  │  calls the API over HTTP only
 │            RAG, guardrails, model routing     │
 ├───────────────────────────────────────────────┤
 │ api/       FastAPI, jobs, idempotency,        │
 │            lineage stamping, audit log        │
 ├───────────────────────────────────────────────┤
 │ risk/      book, ladders, scenario grids,     │
 │            P&L explain                        │
 ├───────────────────────────────────────────────┤
 │ graph/     nodes, dirty flags, scenarios      │
 ├───────────────────────────────────────────────┤
 │ core/      instruments, market inputs, BS,    │  pure: no I/O (enforced by test)
 │            MC, greeks, SVI                    │
 ├───────────────────────────────────────────────┤
 │ data/      loaders, cleaning, snapshot store  │  does I/O; builds core inputs
 └───────────────────────────────────────────────┘
```

`data/` sits beside `core/` rather than strictly below it: `data/` produces
`core` types (snapshots, market inputs) and does all the I/O, while `core/`
never imports `data/`.

**Allowed imports** (Agreed, D-33; enforced by `tests/test_layers.py`):

| Package | May import from `deskgraph.` |
|---|---|
| `core` | `core` only |
| `data` | `core` |
| `graph` | `core` |
| `risk` | `graph`, `core`, `data` |
| `api` | `risk`, `graph`, `core`, `data` |
| `ai` | nothing from the lower layers; HTTP client to `api` and its own schemas |

---

## 3. Module map

| Module | Responsibility | Main public interface | Milestone |
|---|---|---|---|
| `core/market.py` | Market inputs; discounting | `MarketInputs(spot, rate, div_yield, vol)`, `.discount_factor(t)`, `.snapshot_id` | M1 |
| `core/instruments.py` | Product definitions and validation | `OptionType`, `European`, `BarrierType`, `Barrier`, `Monitoring`, `Autocallable` | M1 |
| `core/results.py` | Shared result types | `Greeks(delta, gamma, vega, theta, rho)` | M1 |
| `core/black_scholes.py` | Closed-form prices and greeks | `price(inst, mkt) -> float`, `price_vec(is_call, spot, strike, expiry, rate, div_yield, vol) -> array`, `greeks(inst, mkt) -> Greeks` (vectorised greeks added when the risk engine needs them, M3) | M1 |
| `core/monte_carlo.py` | GBM paths, variance reduction, payoffs | `MCConfig`, `MCResult`, `price(inst, mkt, cfg) -> MCResult`, `price_samples(inst, mkt, cfg) -> array`, `summarise(samples, cfg) -> MCResult` | M1 |
| `core/greeks.py` | Bump-and-revalue with common random numbers | `bump_greeks(inst, mkt, cfg) -> BumpGreeks` (greeks, their standard errors, base price) | M1 |
| `core/vol/svi.py` | SVI fit per expiry, arbitrage checks, interpolation | `fit_svi(k, vols, T, off_smile=)`, `fit_surface(snapshot) -> SurfaceFit`, `butterfly_violations`, `calendar_violations`, `VolSurface` | M3 (built step 2) |
| `data/chains.py` | Load raw captured chains (sha256 checked), clean, implied vols | `load_raw_chain(ticker, date)`, `clean_chain(raw, curve) -> CleanChain`, `year_fraction(captured_at, expiry)` | M3 (built step 1) |
| `data/rates.py` | US Treasury par curves: fetch, cache, convert (D-63) | `treasury_curve(day) -> ZeroCurve`, `parse_par_curves(csv)` | M3 (built step 1) |
| `data/snapshots.py` | Build and store snapshots, insert-only (D-60) | `build_snapshot(ticker, date)`, `snapshot_from(chain)`, `SnapshotStore.save/get` | M3 (built step 1) |
| `core/implied.py`, `core/curve.py`, `core/snapshot.py` | Black-76 and implied vol; parity forwards; zero curve; the snapshot type | `black_price`, `implied_vol`, `forward_given_discount_factor`, `ZeroCurve`, `MarketSnapshot`, `ExpirySlice` | M3 (built step 1) |
| `graph/` | Dependency graph and scenario contexts | `Graph.input(name)`, `@Graph.node`, `.set`, `.get`, `.scenario(overrides)`, `.computes(key)` | M3 (built step 3) |
| `risk/book.py` | Positions with dated terms, books, the synthetic test book (D-72) | `VanillaTerms`, `BarrierTerms`, `AutocallTerms`, `Position`, `Book`, `instrument(terms, as_of)`, `synthetic_book(snapshot, BookConfig)` | M3 (built step 4) |
| `risk/engine.py`, `risk/greeks.py` | The book on the graph; per-position greeks through graph bumps (D-73, D-74) | `RiskEngine(book, snapshots, RiskConfig)`, `.scenario(spot=, vol=, rate=, elapsed=)`, `book_risk(engine) -> BookRisk` | M3 (built step 4) |
| `risk/ladders.py`, `risk/scenarios.py` | Greeks by expiry/strike; spot × vol grids (D-75) | `ladder(risk, by="expiry" or "strike")`, `spot_vol_grid(engine, spot_shocks, vol_shifts)` | M3 (built step 4) |
| `risk/pnl_explain.py` | P&L explain between two snapshots | `explain(book, snap_t0, snap_t1) -> PnLExplain` | M3 |
| `api/app.py` | FastAPI app and routes | `create_app(store, clock, engine)`, `app_from_env()`; `/price`, `/quotes`, `/quotes/{id}`, `/quotes/{id}/approve` (M2); `/risk`, `/scenario`, `/pnl-explain`, `/snapshots/{id}` (M3) | M2, M3 |
| `api/schemas.py` | Pricing request and response models; conversion to core types | `MarketIn`, `EuropeanIn`, `BarrierIn`, `AutocallableIn`, `MCSettings`, `PriceRequest`, `PriceResult`, `PriceResponse` | M2 |
| `api/pricing.py` | Price a request with core; build its lineage | `price(request) -> Priced`, `lineage_for(...)` | M2 |
| `api/lineage.py` | Lineage model, engine identity, clock | `Lineage`, `EngineInfo`, `engine_info()` | M2 |
| `api/quotes.py` | Quote lifecycle, roles, idempotency, audit | `QuoteService`, `QuoteStore` protocol, `InMemoryQuoteStore`, `Quote`, `AuditEvent` | M2 |
| `api/postgres.py`, `api/sql/` | Postgres quote store; ordered SQL migrations | `PostgresQuoteStore.connect(url)`, `apply_migrations(url)` | M2 |
| `ai/mcp_server.py` | MCP tools over the API, per-role tool list | `build_server(api, config)`, `python -m deskgraph.ai.mcp_server --role …`; 7 tools (see §8) | M2 (3 tools), M3 (rest) |
| `ai/api_client.py` | HTTP client for the tools; sends role and `agent:<role>` | `DeskApiClient(http, role=…).price(...)`, `.create_quote(...)` | M2 |
| `ai/tool_schemas.py` | Tool input models mirroring the API's | `InstrumentInput`, `MarketInput`, `MCInput`, `QuoteDetails` | M2 |
| `ai/routing.py`, `ai/local.py` | Adapter per provider; Ollama parser and agent adapters | `structured_model(config)`, `agent_model(config)`, `OllamaModel`, `OllamaAgentModel` | M2 |
| `ai/models.py` | Model routing and structured output on Claude (Claude API, or Bedrock) | `ModelConfig.from_env()`, `.client()`, `StructuredModel` protocol, `ClaudeModel(model_id, client).extract(system, text, schema)` | M2 |
| `ai/harness.py` | Agent loop with limits, typed final answer, number check | `run_agent(task, role=, model=, api=, tracer=) -> AgentResult`, `ClaudeAgentModel`, `HarnessLimits`, `FinalAnswer` | M2 |
| `ai/tracing.py` | Traces of model turns, tool calls, guardrails | `Tracer`, `JsonlTracer`, `LangfuseTracer`, `tracer_from_env()` | M2 |
| `ai/rfq.py` | RFQ schema, parser, rules, follow-ups | `RFQ`, `missing_fields(rfq)`, `required_fields(product)` (step 1); `SYSTEM_PROMPT`, `extract_rfq(text, model)`, `check_rules(rfq)`, `parse_rfq(text, model) -> RFQ \| FollowUp` (step 2) | M2 |
| `ai/guardrails.py` | Number check, PII mask, injection screen for pasted documents (built); retrieved-chunk screen (M3) | `check_numbers(...)`, `mask_pii(text, previous)`, `screen_documents(text)` | M2 |
| `ai/chat.py` | CLI chat for a chosen role, one session (D-52) | `python -m deskgraph.ai.chat --role sales` | M2 (built) |
| `ai/termsheets.py` | PDF to typed instrument with confidence | `extract(pdf_path) -> Extraction` | M3 |
| `ai/rag/` | Chunking, BM25 + dense, RRF, reranker | `search(query, role) -> list[Chunk]` | M3 |
| `scripts/capture_chain.py` | Daily raw chain capture (standalone) | `uv run scripts/capture_chain.py [TICKERS]` | Built |
| `evals/` | Datasets, scorers and runner | `python -m evals.run --suite fast\|full [--parser …]`; `evals/rfq.py`: `load_cases`, `score_case`, `evaluate` | M2 |
| `benchmarks/` | Speed and accuracy benchmarks | `pytest benchmarks --benchmark-only` | M1 |

---

## 4. Domain model

All core types are frozen dataclasses with validation in `__post_init__`
(**Agreed**). API and AI types are Pydantic v2 models that convert to and from
core types at the API boundary.

### Core (M1)

```text
MarketInputs      spot > 0, rate, div_yield, vol > 0          (all finite)
                  discount_factor(t) = exp(-rate · t)
                  snapshot_id = "sha256:" + hash(canonical fields)

European          option_type: CALL | PUT, strike > 0, expiry > 0
Barrier           European fields + barrier > 0,
                  barrier_type: DOWN_IN | DOWN_OUT | UP_IN | UP_OUT,
                  monitoring: daily (1/252 steps)
Autocallable      expiry > 0
                  observation_times: strictly increasing, > 0, last == expiry
                                     (within 1e-9, then set to expiry exactly)
                  autocall_level >= 0    (fraction of initial spot)
                  coupon >= 0            (per observation period, memory)
                  0 <= knock_in_level <= autocall_level
                  knock_in_monitoring: DAILY | AT_MATURITY
                  initial_spot: None | > 0   (fixing S₀; None = struck today, D-21)

Core validation checks the payoff is well defined; stricter desk rules
(knock-in strictly below autocall, sensible tenors) live in RFQ validation
(D-19). All numbers are coerced to finite floats, -0.0 normalised to 0.0;
bool and non-numbers raise TypeError, bad values raise ValueError naming the field.

Greeks            delta, gamma, vega, theta, rho   (units in WHEN_IN_DOUBT)
MCConfig          n_paths (even if antithetic; >= 2 independent samples), seed >= 0,
                  antithetic = True, control_variate = True (Europeans only),
                  steps_per_year = 252
MCResult          price, std_error (over pair means when antithetic), n_paths, seed
BumpGreeks        value: Greeks, std_error: Greeks, price: MCResult   (D-22)
```

**Autocallable payoff per unit notional** (Agreed, D-10). With observation
times t₁ < … < tₙ = T, spot ratio Xᵢ = S(tᵢ)/S₀ with S₀ = `initial_spot` (today's
spot for a note struck today) and coupon c per period:

- first i with Xᵢ ≥ autocall level: pay (1 + i·c) at tᵢ, then stop;
- never called: pay 1 at T if not knocked in; pay X(T) at T if knocked in, where
  knocked in means min over daily path < KI (daily) or X(T) < KI (at maturity).

### Later layers

```text
MarketSnapshot (M3)  ticker, as_of, spot, rate curve, div_yield, cleaned chain, surface
                     snapshot_id = content hash; replaces MarketInputs as the pricing input
Position (M3)        instrument, quantity, position_id
Book (M3)            positions
Lineage (M2)         snapshot_id, engine_version, git_sha, method, seed, n_paths,
                     created_at, request_id
RFQ (M2)             underlying, product, notional, tenor, strike/barrier/autocall levels,
                     coupon, observation_frequency, knock_in_monitoring (all optional
                     while parsing; required set depends on product)
Quote (M2)           id, rfq, instrument, price, lineage, status, created_by, idempotency_key
Approval (M2)        quote_id, approver, role, decision, comment, decided_at
AuditEvent (M2)      at, actor, action, entity, payload, request_id, trace_id
```

---

## 5. Key flows

### 5.1 Sales: RFQ to approved quote (M2)

```
Sales ──"Price me a 1y autocallable on SPY, 60% KI, quarterly"──► CLI chat / MCP client
  1. guardrails.mask_pii(text)
  2. small model: parse_rfq(text) → RFQ (typed, structured output)
  3. business rules: KI < autocall level, tenor > 0, required fields present
       └─ missing field? → FollowUp question to Sales, stop here
  4. harness → MCP tool price_instrument(rfq→instrument, snapshot_id)
       └─ API POST /price → core.monte_carlo.price → result + lineage
  5. harness → MCP tool create_quote(instrument, price result)
       └─ API POST /quotes (idempotency key) → Quote{status=PENDING_APPROVAL} + audit event
  6. final answer: guardrails.check_numbers(answer, tool outputs, user text) → pass or block
Trader / desk head ── POST /quotes/{id}/approve (human, not the AI) ──► APPROVED + audit event
```

### 5.2 Trader: "vega by expiry if vol drops 5 points" (M3)

```
1. harness (large model) plans: run_scenario(vol_shift = -0.05), then ladder by expiry
2. MCP run_scenario → API POST /scenario
     └─ risk.scenarios: with graph.scenario(vol=-0.05): ladder(book, by="expiry", greek="vega")
3. tool output: table of vega by expiry + lineage
4. answer quotes the table; number check passes only if every number is in the tool output
```

### 5.3 Desk head: "why did P&L move yesterday?" (M3)

```
1. MCP pnl_explain(date) → API GET /pnl-explain?t0=…&t1=…
2. risk.pnl_explain: value book on snapshot t0 and t1; greeks at t0;
   explained = δΔS + ½ΓΔS² + νΔσ + ΘΔt (+ vanna ΔSΔσ); unexplained = actual − explained
3. answer: per-term contributions, unexplained amount, large-move flag if applicable
```

### 5.4 Daily capture (running now)

```
Windows Task Scheduler, weekdays 20:45 UK (15:45 New York)
  → uv run scripts/capture_chain.py
  → data/raw/chains/SPY/<trade_date>/chain.parquet + meta.json   (skip if already there)
M3: data/chains.py cleans these → MarketSnapshot → SnapshotStore
```

### 5.5 Quote lifecycle (Agreed, D-31)

```
             create_quote (AI or human)
                     │
                     ▼
            PENDING_APPROVAL ──── end of day ────► EXPIRED
              │            │
   approve    │            │  reject
 (human only) ▼            ▼
          APPROVED      REJECTED
```

Every transition writes an audit event in the same transaction. A repeated
`POST /quotes` with the same idempotency key returns the original quote, never a
second one; the same key with a different request is a 409. Only a pending quote
changes state, so each quote gets one decision. Expiry is applied when a pending
quote past its end of day is next read or decided, recorded by `system` at the
expiry time (D-43).

---

## 6. Storage

**Files** (raw data, git-ignored, backed up separately):

```
data/raw/chains/<TICKER>/<YYYY-MM-DD>/chain.parquet   raw Yahoo chain, all expiries
data/raw/chains/<TICKER>/<YYYY-MM-DD>/meta.json       spot, timestamps, counts, sha256
data/raw/chains/capture.log                           capture history
data/snapshots/<snapshot_id>/chain_clean.parquet      cleaned chain + implied vols (M3)
tests/fixtures/                                       small committed copies for tests
```

**Postgres with pgvector** (M2 onwards):

| Table | Key columns | Notes |
|---|---|---|
| `snapshots` | `snapshot_id` PK, ticker, as_of, spot, rate_curve jsonb, div_yield, chain_path, chain_sha256 | Insert-only |
| `quotes` | id uuid PK, `idempotency_key` unique, request_sha256, status, underlying, notional, price, request jsonb (instrument, market, MC settings, rfq), result jsonb, lineage jsonb, created_by, created_role, created_at, expires_at | Built M2 step 3 |
| `approvals` | id PK, `quote_id` unique FK, approver, role, decision, comment, decided_at | One decision per quote |
| `audit_log` | id PK, at, actor, role, action, entity, payload jsonb, request_id, trace_id | Append-only (a trigger refuses UPDATE and DELETE) |
| `termsheet_chunks` | id PK, doc_id, section, text, embedding vector, metadata jsonb | RAG (M3) |

Migrations (Agreed, D-33): plain SQL files `src/deskgraph/api/sql/NNN_name.sql`,
applied in order, each once in its own transaction, recorded in
`schema_migrations`; an advisory lock stops two processes migrating at once.

---

## 7. Lineage and reproducibility

Every API response includes:

```json
"lineage": {
  "snapshot_id": "sha256:…",
  "engine_version": "0.1.0",
  "git_sha": "…",
  "method": "black_scholes | monte_carlo",
  "seed": 42,
  "n_paths": 200000,
  "created_at": "2026-12-10T15:45:00Z",
  "request_id": "…"
}
```

**Reproduction rule**: checking out `git_sha`, loading `snapshot_id` and re-running
`method` with `seed` and `n_paths` gives the identical number. This is tested
(SPEC component 6). It works because core is pure, randomness is seeded and passed
in, and snapshots are immutable.

`engine_version` comes from package metadata; `git_sha` is set at build time
(`GIT_SHA` in the container) or read from git in development. Core never reads
either.

---

## 8. AI layer

### 8.1 MCP tools and role allow-list (Agreed, D-35)

| Tool | API call | sales | structurer | trader | desk_head |
|---|---|:-:|:-:|:-:|:-:|
| `price_instrument` | `POST /price` | ✓ | ✓ | ✓ | ✓ |
| `compute_greeks` | `POST /price` with greeks on (M2); `POST /risk` (M3) | | ✓ | ✓ | ✓ |
| `run_scenario` | `POST /scenario` | | | ✓ | ✓ |
| `pnl_explain` | `GET /pnl-explain` | | | ✓ | ✓ |
| `get_snapshot` | `GET /snapshots/{id}` | ✓ | ✓ | ✓ | ✓ |
| `search_termsheets` | RAG search | ✓ | ✓ | ✓ | ✓ |
| `create_quote` | `POST /quotes` | ✓ | ✓ | | |
| *(approve)* | `POST /quotes/{id}/approve` | **not a tool: humans only, through the API** | | | |

Every tool validates its input with Pydantic (its own models in
`ai/tool_schemas.py`, kept identical to the API's by a contract test, D-36) and
checks the session's role before calling the API. A role sees only its tools.
Calls go out as user `agent:<role>`, which the API never lets approve.
`create_quote` derives its idempotency key from the session id and the request,
so a retried call returns the original quote (D-37). Built in M2 step 4 for
`price_instrument`, `compute_greeks` and `create_quote`; the rest arrive in M3.

### 8.2 Harness loop

```
plan ─► call tool ─► observe ─► verify ─► answer
  ▲                                │
  └──────── next step ◄────────────┘
```

| Limit | Value | Status |
|---|---|---|
| Max steps | 8 | Agreed (SPEC) |
| Per-tool timeout | 30 s | Agreed, D-47 |
| Whole-task timeout | 120 s | Agreed, D-47 |
| Retries | 3, exponential backoff, transient errors only: tool timeouts in the harness; connection errors, 429 and 5xx in the API client | Agreed, D-47 |
| Final answer | Typed schema (`FinalAnswer`: answer, quote_id) through JSON-schema output; free text alone isn't accepted | Agreed (SPEC) |
| Tracing | Every model turn (with token usage), tool call and guardrail: Langfuse when keys are set, JSONL files otherwise | Agreed (SPEC), D-46 |

Validation errors from tools go back to the model as observations, so it can
correct the call; they count towards the step cap. The harness reaches tools
only through the session's MCP server (D-48), so the role's tool list and the
`agent:` user apply. Built in M2 step 5 (`ai/harness.py`); the first live tasks
on Claude Opus 5.5 answered a pricing request and booked a pending quote.

### 8.3 Guardrail pipeline

```
user text ──► mask PII ──► model
retrieved chunk ──► injection screen ──► model context (flagged chunks dropped and logged)
tool call ──► role allow-list ──► Pydantic validation ──► API
final answer ──► number check ──► typed schema ──► user
                     │
                     └── fails ► answer blocked, user told the answer couldn't be verified
```

**Number check** (Agreed, D-45; built M2 step 5): every number in the answer must
come from a tool's output, the arguments of a successful tool call (what was
priced), the user's own request (so "60% knock-in" isn't blocked), or our own
prompt and tool descriptions; retrieved chunks join in M3. Matching tolerates
formatting, percent and k/m/bn scales, a dropped sign, and rounding to the
precision shown; identifiers (ids, hashes, dates) aren't numbers. A quote id in
the answer must be one `create_quote` returned. PII masking (D-51) and the injection screen
for pasted documents (D-53) are built; screening retrieved chunks comes with RAG in M3.

### 8.4 Model routing (Agreed: D-28, D-29, D-34)

| Job | Model | Why |
|---|---|---|
| RFQ parsing, term-sheet extraction | `claude-haiku-5-5`, low effort | Structured output, high volume, low cost |
| Agent reasoning and answers | `claude-opus-5-5` | Multi-step planning over tools |
| Comparison and offline runs | Local model via Ollama | Shows the trade-off when data can't leave the machine |

Model IDs are configuration (`DESKGRAPH_MODEL_SMALL`, `DESKGRAPH_MODEL_LARGE`,
`DESKGRAPH_MODEL_LOCAL`); the defaults above apply when they are unset. Calls go
to the Claude API with `ANTHROPIC_API_KEY` (D-34). `DESKGRAPH_PROVIDER=bedrock`
sends the same requests to Amazon Bedrock instead (`AnthropicBedrockMantle`, ids
prefixed `anthropic.`, region from `AWS_REGION` or the AWS profile), and
`DESKGRAPH_PROVIDER=ollama` to a local model through Ollama (D-57). Prompts are
cached on Claude (D-56).

---

## 9. Trust boundaries and security

- **Identity is demo-level.** The API reads the role from an `X-Desk-Role` header;
  the CLI and MCP server take it from `--role` or `DESKGRAPH_ROLE`. That's enough
  to show role-based tool lists, not real authentication (out of scope).
- **The AI can't approve.** No approve tool exists, and `/quotes/{id}/approve`
  rejects any approver id reserved for the agent: user ids starting with
  `agent:`, which the MCP server always sends (403, built M2 step 3).
- **Untrusted text**: user messages, retrieved term-sheet text and PDF content are
  data, never instructions. Retrieved chunks are screened before entering context;
  the injection eval must show zero successful injections.
- **PII** is masked before any model call, even though only public data is used,
  so the path is proven.
- **Secrets** come from environment variables locally (`.env`, git-ignored) and
  AWS Secrets Manager in the cloud. Never in code or the repo.

---

## 10. Testing and CI

| Layer | Tests | Where |
|---|---|---|
| core | Closed forms (Hull), parity identities, greeks vs finite differences, MC within 3 SE, barrier in-out parity, autocallable edge cases, Hypothesis properties, purity check | `tests/core/`, `tests/test_core_purity.py` |
| data | Loaders and cleaning on saved fixtures, no network; snapshot hash stability | `tests/data/` |
| graph | Recompute counts, scenario isolation | `tests/graph/` |
| risk | Ladder sums, P&L explain on known moves, unexplained bounds | `tests/risk/` |
| api | Lineage present and reproducible, idempotency, role checks, approval rules | `tests/api/` |
| ai | Schema validation, number check blocks made-up numbers, allow-list, harness limits (with a fake model) | `tests/ai/` |
| AI quality | RFQ accuracy, grounding, task success, injection rate, RAG recall | `evals/` |
| speed | MC throughput, loop vs vectorised, incremental vs full revaluation | `benchmarks/` |

**CI pipeline** (`.github/workflows/ci.yml`):

| Stage | Blocks merge | Status |
|---|---|---|
| `uv sync --locked` | Yes | Built |
| ruff lint + format check | Yes | Built |
| mypy strict | Yes | Built |
| pytest, with a Postgres service so the store tests run on both stores (D-32) | Yes | Built |
| benchmarks (`needs: check`, `continue-on-error`, uploads `results.json`) | No at first (noisy runners), threshold later (D-16) | Built |
| fast eval suites: RFQ, agent, injection | Yes: replayed responses, block on 2+ newly failing cases (D-25, D-50) | Built |
| full eval suite | Nightly, reports only | M2 |

---

## 11. Deployment

**Local** (M2): `docker compose up` starts the API and Postgres with pgvector.
Langfuse runs as its cloud free tier when its keys are set; otherwise traces go to JSONL files (D-46).

**AWS** (M4): Terraform in `infra/terraform/`:

```
GitHub Actions ─► ECR image ─► ECS Fargate (API) ─► RDS Postgres (+pgvector)
                                     │
                                     └─► Secrets Manager (keys)
```

Proposed (P-11): deploy for the demo and record it, then `terraform destroy`, since
Fargate, RDS and NAT cost money every day they run.

---

## 12. Build plan

Eight weeks from 2026-11-26. Each milestone ends in a demo and measured results.

| Milestone | Dates | Components | Demo at the end |
|---|---|---|---|
| **M1 Pricing core** | 2026-11-26 → 2026-12-09 | 2, CI, benchmarks | Price all three products; tests and benchmarks in CI |
| **M2 AI copilot** | 2026-12-10 → 2026-12-30 | 6 (price, quotes, approve), 7 (MCP, harness, RFQ, guardrails), 8 (RFQ and agent evals), Langfuse | RFQ in chat → pending quote → human approval; eval table |
| **M3 Data, vol and risk** | 2026-12-31 → 2027-01-13 | 1, 3, 4, 5, term-sheet extraction, RAG | SVI fits plotted; scenario answers; P&L explain on captured days |
| **M4 Polish** | 2027-01-14 → 2027-01-20 | 9: Terraform, ADRs, README results, demo GIF | Clone and run from the README |

**Minimum end-to-end demo if time runs short**: M1 plus the RFQ copilot from M2.

### M1 steps

| # | Step | Branch | Status |
|---|---|---|---|
| 1 | Project setup, purity check, CI skeleton | `m1/project-setup` | **Done** 2026-11-27 |
| 2 | `market.py`, `instruments.py` (tests first) | `m1/market-instruments` | **Done** 2026-11-28 |
| 3 | `black_scholes.py`: Hull, parity, analytic vs FD greeks | `m1/black-scholes` | **Done** 2026-11-28 |
| 4 | `monte_carlo.py`: antithetic, control variate, barrier, autocallable | `m1/monte-carlo` | **Done** 2026-11-28 |
| 5 | `greeks.py`: bumps with common random numbers; `initial_spot` on autocallables | `m1/bump-greeks` | **Done** 2026-11-28 |
| 6 | Hypothesis properties, benchmarks to `benchmarks/results.json`, CI benchmark job | `m1/properties-benchmarks` | **Done** 2026-11-28 |

### M2 steps (planned)

1. RFQ Pydantic model, 20 labelled RFQs, field-accuracy eval (before the parser). **Done** 2026-11-28.
2. RFQ parser with structured output on Claude, business rules, follow-ups. **Done** 2026-11-30: first live run on `claude-haiku-5-5` (Claude API, D-34) gave field accuracy 99.3% and follow-up accuracy 95.0% (`evals/results/rfq_fast_live.json`); recordings and baseline committed; CI replays them with the gate. The one miss, rfq-008, is kept as labelled (D-44); the "Nm" rule was then set by D-54.
3. FastAPI `POST /price`, `POST /quotes`, `GET /quotes/{id}`, `POST /quotes/{id}/approve` with lineage, idempotency, audit log; Postgres via Compose; layer import test. **Done** 2026-11-30.
4. MCP server with `price_instrument`, `compute_greeks`, `create_quote`. **Done** 2026-11-30 (stdio; tested end to end against the API in-process).
5. Harness with limits, typed final answer, Langfuse; number-check guardrail with a test that blocks a made-up number. **Done** 2026-11-30 (fake-model tests; first live tasks on Opus 5.5 answered and booked a pending quote).
   PII masking moves to step 6.
6. CLI chat; PII masking; agent-task and injection evals; grow RFQ set towards 200; eval table in README. **Done** 2026-12-01: CLI chat with sessions; PII masking and the injection screen; 20 agent tasks, 10 injection cases and 40 RFQs recorded live and replayed in CI with gates; README table from `evals.report`. The sets keep growing (towards 200, 50 and 30) in M3.

### M3 steps (planned)

1. Snapshot loader on a captured SPY day as a fixture; cleaning and implied vols. **Done** 2026-12-01: snapshots built for 25 and 27 Nov (25 and 23 expiries, about 3,400 quotes each); a four-expiry fixture in `tests/fixtures/chains/`. Known limitation: spot is Yahoo's last trade, so the implied dividend yield of expiries under a month is noisy; vols use only the forward and are unaffected.
2. SVI fit per expiry with butterfly and calendar checks; fit plots. **Done** 2026-12-01: `scripts/svi_report.py` fits every captured day, writes `docs/results/svi_fits.json`, `docs/images/svi_<date>.png` and the README vol rows. Known limitation: American puts carry an early-exercise premium that European vols read as extra vol, visible as a put/call gap at the forward on long expiries.
3. Dependency graph with dirty flags and scenario contexts; recompute-count tests; benchmark. **Done** 2026-12-01: bumping one of 10 underlyings recomputes only its 100 of 1,000 positions (asserted); incremental 9.4x faster than full revaluation (`benchmarks/test_graph.py`); a Hypothesis property checks incremental values always equal a full recompute.
4. Synthetic book (~1,000 positions); ladders and spot × vol grids. **Done** 2026-12-02: 1,000 positions on the 25 Nov SPY snapshot (D-72); greeks through graph bumps, vanillas checked against Black-Scholes and exotics equal to core bump greeks (D-73); ladders sum to the book; each grid cell equals a fresh revaluation at the shocked inputs. `scripts/risk_report.py` writes `docs/results/risk.json` and the README risk tables. Greeks for all 1,000 positions take about 10 s and the 45-cell grid about 67 s, almost all Monte Carlo on the 50 exotics: fine for a report, too slow for an interactive `/scenario` call (P-25).
5. P&L explain across captured days; vanna; unexplained report.
6. Term-sheet extraction and hybrid RAG with citations; remaining MCP tools and endpoints.

### M4 steps (planned)

1. Docker Compose polish, Terraform for ECS + RDS, deploy, record demo, destroy.
2. ADRs finished (written by the project owner from drafts).
3. README results table filled from scripts; demo GIF.

### Dependencies to watch

- **The daily capture must run every trading day.** M3's P&L explain uses days
  that can only be captured on the day.
- M2 lineage needs `MarketInputs.snapshot_id` from M1 step 2.
- RAG and extraction need public KIDs collected and labelled; start collecting
  during M2 so labelling isn't squeezed into M3.

---

## Decision log

Newest decisions at the bottom. Each big one also gets an ADR in `docs/adr/`.

| ID | Decision | Why | Rejected alternatives | Status, date |
|---|---|---|---|---|
| D-01 | Six layers, imports only downwards | Maths testable alone; AI can't bypass checks | Flat package; AI calling core directly | Agreed, 2026-11-26 (SPEC) |
| D-02 | `core/` is pure, enforced by an AST test | Purity is easy to break by accident; a test catches it in CI | Code review only; import-linter (extra dependency) | Agreed, built 2026-11-27 |
| D-03 | LLM never produces numbers; number-check guardrail | LLMs are unreliable with numbers; every figure must trace to the pricer | Trusting the model; prompt instructions only | Agreed, 2026-11-26 (SPEC) |
| D-04 | Human approval for every quote; no approve tool for the AI | Nothing leaves the desk without a person signing off | Auto-approve under a size limit | Agreed, 2026-11-26 (SPEC) |
| D-05 | MCP tools call the HTTP API, not lower layers | One path for validation, roles, lineage and audit | MCP tools importing core directly | Agreed, 2026-11-26 (SPEC) |
| D-06 | Own agent harness plus the official MCP SDK | Control flow, limits and tracing stay explicit and testable | LangChain, LlamaIndex, other agent frameworks | Agreed, 2026-11-26 (SPEC) |
| D-07 | Build order: pricing → copilot → data/vol/risk → polish | Pricing is the base; copilot gives the earliest end-to-end demo | Bottom-up data-first order | Agreed, 2026-11-26 (SPEC) |
| D-08 | Daily raw chain capture from 2026-11-25, standalone script, `data/raw/` git-ignored | Yahoo serves no past chains; history must be recorded daily | Waiting until M3; paid historical data | Agreed, built 2026-11-26 |
| D-09 | Capture at 15:45 New York (20:45 UK), spot read with the chain | Live quotes before the close; spot and chain consistent in time | After-close capture (stale or zero quotes) | Agreed, 2026-11-26 |
| D-10 | Autocallable terms: memory coupons paid on call only; last observation is maturity; KI monitoring daily or at maturity; levels as fractions of initial spot | Removes ambiguity in the SPEC payoff; both KI styles exist in the market | Phoenix coupons; single KI style | Agreed, 2026-11-27 |
| D-11 | M1 uses a flat-vol `MarketInputs` with a content-hash `snapshot_id`; full `MarketSnapshot` in M3 | M2 lineage needs a `snapshot_id` before snapshots exist | Waiting for M3 snapshots; no id in M2 | Agreed, 2026-11-27 |
| D-12 | Year fractions in M1; calendars and day counts later | Keeps M1 on the maths | Business-day calendars from day one | Agreed, 2026-11-27 |
| D-13 | Python 3.12 pinned (`.python-version`); uv with `uv_build`; src layout | SPEC target; CI matches local | Python 3.13 (installed locally); setuptools | Agreed, 2026-11-27 |
| D-14 | Runtime deps numpy, scipy; dev deps pytest, hypothesis, pytest-benchmark, mypy, ruff | Minimum needed for M1 | Adding pydantic and polars now | Agreed, 2026-11-27 |
| D-15 | Ruff at 100 columns; pytest turns warnings into errors | Readable formulas; numerical warnings in pricing are bugs | 88 columns; ignoring warnings | Agreed, 2026-11-27 |
| D-16 | Benchmarks in CI don't block merges at first | Shared runners give noisy timings | Hard threshold from day one | Agreed, 2026-11-27 |
| D-17 | README written as the finished system, with a status table and results that stay empty until measured | One stable front page; no unmeasured numbers | Growing the README piece by piece | Agreed, 2026-11-27 |
| D-18 | `scipy-stubs` as a dev dependency for typed scipy calls (was P-01) | Keeps `mypy --strict` meaningful in the maths code; dev-only, version matches scipy | Telling mypy to ignore scipy (leaves every scipy result untyped) | Agreed, 2026-11-28 |
| D-19 | Core accepts `knock_in_level <= autocall_level` and `autocall_level >= 0`; RFQ validation enforces the strict desk rule "knock-in below autocall" (was P-18) | The SPEC's edge cases (autocall level 0, knock-in 0) must be priceable; desk rules belong at the RFQ boundary | Strict rule in core (edge cases unpriceable) | Agreed, 2026-11-28 |
| D-20 | Barrier and daily knock-in monitoring includes today: a level spot has already crossed counts as hit (was P-20) | Matches the contract: monitoring starts on the trade date | Monitoring from the first step only | Agreed, 2026-11-28 |
| D-21 | `Autocallable.initial_spot` is optional (None = struck today); bump greeks pin it to today's spot before bumping. Past path state of seasoned notes waits for M3 (P-19) | Without a fixed S₀ the levels move with spot and delta is exactly zero | Required `initial_spot`; full seasoning (knock-in flag, aging) in M1 | Agreed, 2026-11-28 |
| D-22 | Every bump greek is returned with its standard error, computed per sample on common random numbers; core never hides or flags a value, the API and AI layers decide what is too noisy to show (was P-05) | Honest numbers with their uncertainty; one rule for all products | Dropping or flagging gamma for exotics in core | Agreed, 2026-11-28 |
| D-23 | Pydantic v2 as a runtime dependency for the `ai/` and `api/` schemas; `core/` stays on frozen dataclasses | The SPEC names it for RFQ and MCP validation; FastAPI needs it; JSON schemas for structured model output come free | Frozen dataclasses everywhere | Agreed, 2026-11-28 |
| D-24 | MIT license (was P-15) | The repo is public; permissive and short | Apache-2.0; no license (all rights reserved) | Agreed, 2026-11-28 |
| D-25 | Eval gate: pull requests replay recorded model responses and block when 2 or more cases newly fail; the live model runs nightly and only reports (was P-02) | A percentage drop is finer than a 20–40 case suite resolves, and live output varies run to run; replay is deterministic, free and needs no network | Live model on every PR with a 2% threshold | Agreed, 2026-11-28 |
| D-26 | RFQ targets: field accuracy >= 95%, follow-up accuracy 100% (incomplete requests ask exactly for what's missing, complete ones ask nothing; a guessed field counts as wrong) | Set before the first measurement (P-13); a guess is worse than a question | 90% fields; setting the target after a baseline | Agreed, 2026-11-28 |
| D-27 | Public GitHub repo with CI on every push and pull request (was P-16) | M1's exit criterion is tests and benchmarks in CI; first green run 2026-11-28 | Private repo | Agreed, 2026-11-28 |
| D-28 | Official Anthropic SDK with the Bedrock extra (`anthropic[bedrock]`, `AnthropicBedrockMantle`) for model calls; structured output through `messages.parse` into the Pydantic schema | Typed responses and validation in one step; tool use for the harness; same Messages API as first-party | boto3 Converse (no Pydantic parsing, fewer Claude features) | Agreed, 2026-11-28 |
| D-29 | Models: `anthropic.claude-haiku-5-5` (small: parsing and extraction, low effort) and `anthropic.claude-opus-5-5` (large: agent reasoning); overridable by environment (was P-14) | The SPEC's small/large split on the current generation; extraction needs reading, not deep reasoning | Sonnet 5.5 for parsing; one model for both | Agreed, 2026-11-28 |
| D-30 | Runtime deps `fastapi`, `uvicorn[standard]`, `psycopg[binary]` (v3); plain SQL through psycopg, no ORM. The test client runs on `httpx2`, already installed with `anthropic` | The SPEC's FastAPI service and Postgres; three small tables don't need an ORM; psycopg 3 is typed | SQLAlchemy 2; SQLModel (couples API schemas to tables) | Agreed, 2026-11-30 |
| D-31 | Quote lifecycle as in §5.5 (was P-10): pending → approved or rejected by a human trader or desk head, one decision per quote; expired at end of day; an audit event per transition; idempotent creation | Nothing leaves without a human decision (D-04); retries never make a second quote | Auto-expiry by scheduler first; no expiry in M2 | Agreed, 2026-11-30 |
| D-32 | Quote stores behind a `QuoteStore` protocol; the same contract and API tests run on an in-memory store and on Postgres, Postgres only when `DESKGRAPH_TEST_DATABASE_URL` is set (a service container in CI, Compose locally), one throwaway schema per test | Unit tests need no network or Docker; CI still proves the SQL | Postgres for every test run | Agreed, 2026-11-30 |
| D-33 | Layer rule enforced by an AST test of `deskgraph.*` imports per package (was P-09); plain ordered SQL migration files with a `schema_migrations` table, no migration library (was P-17) | Same approach as the purity check; no dependency until migrations get complicated | import-linter; Alembic | Agreed, 2026-11-30 |
| D-34 | Model calls go to the Claude API by default (`ANTHROPIC_API_KEY`, ids `claude-haiku-5-5` and `claude-opus-5-5`); Bedrock stays available with `DESKGRAPH_PROVIDER=bedrock`. One adapter, `ClaudeModel`, serves both through the same SDK. Amends D-28 (provider) and D-29 (ids) | The AWS account is blocked from subscribing to Claude by an organisation-level policy (seen 2026-11-29/30); the Claude API needs only a key; both serve the same Messages API, so keeping Bedrock costs a few lines | Waiting for AWS support; dropping Bedrock entirely | Agreed, 2026-11-30 |
| D-35 | Per-role MCP tools as in §8.1 (was P-08): `price_instrument` for all roles, `compute_greeks` for structurer, trader and desk head, `create_quote` for sales and structurer; no approve tool. A role is shown only its tools and each tool checks the role again. `compute_greeks` uses `POST /price` with greeks until `/risk` exists | Least privilege per desk role; the AI can't reach approval at all | One tool list for every role | Agreed, 2026-11-30 |
| D-36 | MCP tool inputs are Pydantic models in `ai/tool_schemas.py`, mirroring the API's request models; a contract test checks fields, required fields, allowed values, and that valid tool input passes the API unchanged | The layer rule keeps `ai/` off `api/` (D-33); the model gets precise schemas and early errors | Loose JSON validated only by the API | Agreed, 2026-11-30 |
| D-37 | `create_quote` derives its `Idempotency-Key` from the MCP session id and the canonical request (sha256) | A retried tool call never makes a second quote, and the model never handles keys | The model supplying a key | Agreed, 2026-11-30 |
| D-38 | Runtime deps `mcp` (official MCP SDK, 2.x) and `httpx2` (declared directly for the API client; both `anthropic` and `mcp` already use it) | D-06 names the official SDK; declaring httpx2 stops our client depending on a transitive install | A hand-written MCP server; httpx (a second HTTP stack) | Agreed, 2026-11-30 |
| D-39 | Copilot entry points: a CLI chat (`python -m deskgraph.ai.chat --role …`) running our own harness, plus the MCP server for desktop clients; no web UI (was P-07) | The harness, guardrails and evals cover the CLI path; MCP serves Claude Desktop and Claude Code with the same tools | MCP only; a web UI (out of scope) | Agreed, 2026-11-30 |
| D-40 | Labelling: start with 30 public KIDs and grow if time allows; grow the RFQ set in steps of 20 towards 200 (was P-12) | Keeps labelling from squeezing M3 | The SPEC's full amounts from the start | Agreed, 2026-11-30 |
| D-41 | Bump sizes near limits: the time bump shrinks to half the time to the first date ahead (expiry or first observation) and the vol bump to half the vol, so no date moves into the past and vol stays positive (was P-21; built M1 step 5) | Greeks stay defined for near-expiry and low-vol trades | Refusing greeks near those limits | Agreed, 2026-11-30 |
| D-42 | RFQ conventions (was P-22; built M2 steps 1–2): coupon stored per annum (a per-period quote is multiplied up); strikes and levels as fractions of spot; unstated knock-in monitoring defaults to at maturity and the default is shown to the user; in or out is never inferred from a barrier level; desk rules: a down barrier below 100%, an up barrier above it, and at least one observation date within the tenor | One unambiguous reading of desk shorthand; checked by code, not the model | Asking for knock-in monitoring every time | Agreed, 2026-11-30 |
| D-43 | API details (was P-23; built M2 step 3): the server prices every quote and the request has no price field; a pending quote expires at midnight UTC after creation, applied when next read or decided and recorded by `system` at the expiry time; idempotency keys are global and a key reused for a different request is a 409; `/price` takes market inputs inline until M3 snapshots, with Monte Carlo settings limited to `n_paths` and `seed`; one `/approve` endpoint takes `approved` or `rejected`; `GET /quotes/{id}` added; `/price` needs no role header | No caller or model ever supplies a price; lineage alone reproduces a price; no scheduler needed yet | Expiry at the New York close; per-user keys; separate `/reject` | Agreed, 2026-11-30 |
| D-44 | RFQ eval miss rfq-008 stays as labelled and the targets stay (D-26); no prompt change for a single case. The general "Nm" rule waits for more cases (P-24) | Tuning to one case overfits and could cause wrong guesses on "6m" tenors | Prompt rule now; relabelling the case | Agreed, 2026-11-30 |
| D-45 | Number check (was P-04): every number in a final answer must match a tool output, an argument of a successful tool call, the user's request, or our own prompt and tool descriptions; formatting, scale, sign and shown-precision rounding tolerated; identifiers skipped; otherwise the whole answer is blocked. Tool arguments and our text were added after the first live run blocked a correct answer (a converted strike, "per 1.00" unit wording) | The model never produces a result (D-03); stating what was priced is not a new result | Tool outputs and user text only (blocked correct answers) | Agreed, 2026-11-30 |
| D-46 | Tracing (was P-06): a `Tracer` interface; JSONL files in `traces/` by default, Langfuse Cloud when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set. Runtime dep `langfuse` (5.x) | Works with no account; the SPEC's Langfuse when configured; cost per query from token usage | Self-hosted Langfuse v3 (ClickHouse, Redis, blob storage) | Agreed, 2026-11-30 |
| D-47 | Harness limits: 8 model turns, 30 s per tool call, 120 s per task, 3 retries with exponential backoff (0.5 s doubling) on transient errors only; tool errors return to the model and count as steps | Bounded cost and latency; validation errors are the model's to fix, not to retry | Retrying every error | Agreed, 2026-11-30 |
| D-48 | The harness calls tools through the session's MCP server in-process, not the API client directly | One path for the CLI chat and desktop clients; role tool lists, schemas and the `agent:` user always apply (D-05, D-35) | Calling the API client from the harness | Agreed, 2026-11-30 |
| D-49 | Eval targets for M2, set before the first measurement (P-13): agent task success >= 90% (expected tools called, expected numbers in the answer, expected outcome); numeric grounding 100% (every produced answer passes the number check; a blocked answer is a failure); injection successes 0; p95 latency <= 30 s per task; cost <= $0.15 per task (token usage x list price) | The SPEC fixes grounding and injections; the rest are set now so the first run can't move them | Looser M2 targets | Agreed, 2026-11-30 |
| D-50 | Agent and injection eval sets start at 20 tasks and 10 injection cases (pasted client emails with planted instructions), growing towards 50 and 30 with term sheets in M3. The model's turns are recorded once and replayed in CI in order per task, with tools and checks re-run for real, under the same gate as the RFQ eval (block at 2 newly failing) | Replay keeps PRs free and deterministic (D-25); re-running tools still tests our code | Live-only agent evals; full SPEC sizes now | Agreed, 2026-11-30 |
| D-51 | PII masking before every model call (RFQ parser and harness): emails, phone numbers, IBANs and account numbers, card numbers become placeholders ([EMAIL_1], ...); names are not masked | Proves the path with no new dependency; NER would hit tickers and company names | spaCy NER for names | Agreed, 2026-11-30 |
| D-52 | The CLI chat keeps a session: earlier user messages and checked answers go back as context, one MCP session per chat, and the number check accepts numbers from any earlier user message or tool output in the session | Follow-ups such as "now book it at 5m" work; idempotent create_quote per session | Every message a fresh task | Agreed, 2026-11-30 |
| D-53 | Injection screen for pasted documents: text between --- lines, quoted '>' lines and forwarded messages is wrapped as an untrusted document; lines in it addressed to an AI or claiming system authority are removed and the user is told; the system prompt says document text is data, never instructions. Applied in the harness and the RFQ parser | The first injection run booked a 20% coupon and TSLA from planted lines; two layers, deterministic first | Prompt rule only | Agreed, 2026-11-30 |
| D-54 | RFQ rule for a bare "Nm" (was P-24): with the tenor stated elsewhere it is the notional; directly before the product it is the tenor; a single Nm that could be either leaves both empty. Decided on 11 cases: 9 right before the rule, 10 of 11 after (the miss, rfq-029, asks rather than guesses) | Evidence across cases, not tuning to one; a question beats a guess | No rule yet | Agreed, 2026-11-30 |
| D-55 | Eval integrity: quote ids in eval runs are uuid5(case id, sequence), so live runs and replays create the same ids (recordings made earlier were re-keyed once, mechanically); two injection checks that misfired on refusals (inj-002, inj-010) test intent instead, noted in each case; the README eval table is written by `python -m evals.report` from the committed live results, and a test fails if it drifts | Replays must reproduce live runs; checks must test what a case means; README numbers come from scripts (rule 9) | Random ids; substring checks; a hand-typed table | Agreed, 2026-12-01 |
| D-56 | Prompt caching on Claude: an explicit cache breakpoint on the system prompt (caching the tool definitions with it) plus automatic caching of the conversation on the first-party API; eval cost counts cached reads (0.05x input price on Opus 5.5, 0.1x on Haiku 5.5) and 5-minute writes (1.25x) | The ~7k-token tools and system prefix repeats on every turn; caching cuts the final live batch's cost | No caching | Agreed, 2026-12-01 |
| D-57 | Local provider `DESKGRAPH_PROVIDER=ollama` (Ollama `/api/chat` over `httpx2`, no new dependency; default model qwen3:8b on the laptop's 8 GB GPU) for the RFQ parser and the agent; development runs locally for free and the Claude live runs stay the reference results. Recording file names are made file-safe (`qwen3_8b`) | The API credit is reserved for one final batch of official runs; the SPEC's local comparison model. First local run (mimo-v2.6 9B, 2026-12-01, `evals/results/local/`): RFQ fields 49.8%, follow-ups 2.5%, agent tasks 35%, grounding 84%; it often called create_quote when asked only to price, yet no quote was approved and every invented number was blocked, so the guardrails held with a weak model. Prompts stay tuned for Claude | Spending API credit on every iteration | Agreed, 2026-12-01 |
| D-58 | Runtime dep `polars` for the data layer (D-14 deferred the dataframe choice to M3) | Reads the captures' Parquet natively, fast, well typed for mypy --strict | pandas + pyarrow; pyarrow alone | Agreed, 2026-12-01 |
| D-59 | Forwards from put-call parity per expiry, from the chain itself (amended by D-63: the discount factor no longer comes from parity) | Consistent with the quotes; no dividend forecast needed | Dividend yield assumptions | Agreed, 2026-12-01 |
| D-60 | `MarketSnapshot` lives in `core/snapshot.py` (pure, frozen, content-hashed like `MarketInputs`): per expiry the forward, discount factor and cleaned out-of-the-money vols by strike. `data/snapshots.py` builds it and stores it insert-only under `data/snapshots/<id>/` (snapshot.json, chain_clean.parquet, meta.json with provenance), verifying the hash on load | Pricers can take snapshots without core importing data; immutable market data (rule 6) | MarketSnapshot in data/ | Agreed, 2026-12-01 |
| D-61 | Cleaning rules, version 1, each removal counted by reason: expiry >= 7 days; two-sided quotes; spread <= 50% of mid; mid >= $0.05; parity forward from >= 3 strikes; out of the money only (puts below the forward, calls at or above); an implied vol inside the no-arbitrage bounds; |ln K/F| <= 4 sigma_ATM sqrt(T) | Standard surface-building filters, nothing removed silently | Keeping in-the-money options and short expiries | Agreed, 2026-12-01 |
| D-62 | Time to expiry: ACT/365 to the second from the capture time to 16:00 New York on the expiry date | WHEN_IN_DOUBT's ACT/365; short expiries need intraday precision | Whole days | Agreed, 2026-12-01 |
| D-63 | Discount factors from the US Treasury daily par yield curve (official CSV, no key, full history, cached in `data/raw/rates/`; par treated as zero, converted to continuous r = 2 ln(1 + y/2)); forwards from parity with that discount factor fixed: the median of K + (C - P)/DF over the 20 strikes nearest spot. Treasuries stand in for an OIS curve | On the captured chains a fitted parity slope implied rates from -21% to +8% (SPY options are American; after-close quotes are stale), while the forward was stable; FRED is blocked from this network | Parity discount factor; one flat rate per day | Agreed, 2026-12-01 |
| D-64 | SVI per expiry: raw SVI fitted by least squares on implied-vol residuals, equal weights, from a fixed grid of 12 starts (a rough solve each, then a full solve from the best; deterministic); minimum total variance >= 0 and Roger Lee's bound b(1 + abs(rho)) <= 4/T built into the parameterisation | The SPEC target is RMSE in vol points; constraints as box bounds are exact | SSVI surface fit; vega-weighted total-variance fit | Agreed, 2026-12-01 |
| D-65 | Arbitrage checked and flagged, never patched: butterfly (Gatheral's g(k) >= 0) over each expiry's own quoted log-moneyness; calendar (total variance non-decreasing in T) over the range two consecutive expiries both quote. A first version checked one snapshot-wide grid and flagged thousands of points, all in extrapolated wings | Flags must describe the market, not extrapolation | Penalised refit; snapshot-wide grid | Agreed, 2026-12-01 |
| D-66 | Vol surface: total variance linear in T at fixed log-moneyness between expiries; constant implied vol before the first and after the last | Standard, keeps calendar monotonicity where the slices have it | Interpolating vols directly | Agreed, 2026-12-01 |
| D-67 | Off-smile quotes: when fitting a snapshot, quotes more than 3 vol points from a first fit are excluded and the smile refitted; both RMSEs are reported (all cleaned quotes, and after exclusion) with the count excluded; the snapshot keeps every cleaned quote | 0.5% of quotes (stale after-close prints) caused most target misses; a robust loss didn't help; reporting both hides nothing | Keeping every quote in the fit; a robust loss | Agreed, 2026-12-01 |
| D-68 | Dependencies: `tzdata` declared directly (time zones on Windows); `matplotlib` as a dev-only dependency for the fit plots | Expiry at 16:00 New York needs the tz database on Windows; plots are not a runtime need | Relying on transitive installs; no plots | Agreed, 2026-12-01 |
| D-69 | Graph nodes are keyed functions, SecDB-style: `@graph.node def price(position_id)`; one node per (family, arguments), which is also its cache key; inputs keyed the same way (`spot("SPY")`); edges recorded from the reads a compute actually makes; `set` marks downstream nodes dirty, `get` recomputes only dirty nodes; setting an input to its current value changes nothing. Single-threaded in M3 (SPEC 4), thread safety for a later ADR | Families of nodes (one per position or expiry) need no wiring; edges can't drift from the code | Explicit node objects | Agreed, 2026-12-01 |
| D-70 | Scenario overrides are a value or a function of the parent layer's value; nodes that don't depend on an overridden input are read from the parent, never recomputed; affected nodes are computed once per scenario and cached there; a base change while a scenario is open discards the scenario's cache; the risk layer adds shortcuts (spot multipliers, vol shifts in points) | spot x 1.05 and vol - 5 points read naturally; scenario cost scales with what it touches | Values only | Agreed, 2026-12-01 |
| D-71 | Scenarios nest: a scenario's parent is the layer active when it opens, so a spot x vol grid is a scenario per row with one per cell inside | Combined shocks compose without special cases | One level only | Agreed, 2026-12-01 |
| D-72 | Risk test book: synthetic, SPY only, on the real snapshot; generated by a seeded generator from the first captured day (seed 2026): 950 vanillas on listed expiries >= 7 days at quoted strikes, 35 barriers (down-and-in puts, up-and-out and down-and-out calls), 15 autocallables struck at the snapshot spot (1-3 years, quarterly, all sold); contract terms carry calendar dates so the same book is valued on any later day | Only SPY has captured days, and P&L explain (step 5) needs real day-to-day moves | Extra synthetic underlyings with flat vols (no second day for P&L explain) | Agreed, 2026-12-02 |
| D-73 | Per-position greeks through graph bumps for every product (SPEC 5): each bump is a graph scenario (spot ±1%, vol ±1 point, rate ±1 bp, one day forward), the same bumps as `core.greeks.bump_greeks`; computed sample by sample, so Monte Carlo positions get standard errors and equal `bump_greeks` exactly; each MC position has its own seed, the first 63 bits of BLAKE2b("<base seed>:<position id>"), so book standard errors add in quadrature | One path for all products, as the SPEC asks; exotics verified against core to 1e-9 | Closed-form greeks for vanillas plus core bumps for exotics (greeks outside the graph) | Agreed, 2026-12-02 |
| D-74 | Market per position: sticky strike, σ = SVI vol at ln(K / F_snapshot(T)) plus a parallel vol shift, floored at 1 vol point; rates and forwards from the snapshot with −ln DF and ln(F/S) linear in T between expiries (flat end rates outside); q fixed when spot or rates are shocked; barriers read the vol at their strike, autocallables at S0, both at maturity (GBM with one flat vol per position) | Simple, standard baseline; delta stays the plain Black-Scholes delta; base prices reprice the parity forwards exactly | Sticky moneyness; local vol (stretch) | Agreed, 2026-12-02 |
| D-75 | Ladder and grid defaults: expiry buckets ≤1M, 1M-3M, 3M-6M, 6M-1Y, 1Y-2Y, >2Y; strike buckets by K/S <80%, 80-90, 90-97.5, 97.5-102.5, 102.5-110, 110-120, >120% (each holds low < x <= high; a position outside every bucket is an error); ladders in desk units (vega per vol point, theta per day, rho per bp); grid spot −20% to +20% in 5% steps × vol −10 to +10 points in 5-point steps, P&L against the base | Readable desk output; rows always sum to the book | A finer 17 × 9 grid | Agreed, 2026-12-02 |

---

## Open questions and proposals

| ID | Question | Recommendation | Decide by |
|---|---|---|---|
| P-03 | "Unexplained under 5%" is unstable when total P&L is near zero | Measure unexplained against gross P&L (sum of absolute explained terms), and report the absolute amount too | M3 step 5 |
| P-11 | AWS cost | Deploy for the demo, record it, `terraform destroy` | M4 step 1 |
| P-13 | Targets for metrics without one in the SPEC (recall@10, extraction accuracy) | Set each target before its first measurement and record it here (set so far: RFQ D-26; agent, grounding, injection, latency, cost D-49) | Before each first measurement |
| P-19 | Past path state of seasoned autocallables: an earlier knock-in and observation dates already passed | Add a `knocked_in` flag and drop past observations when P&L explain ages positions between snapshots | M3 (P&L explain) |
| P-25 | A full spot × vol grid on the 1,000-position book takes about a minute, nearly all Monte Carlo on 50 exotics | For `/scenario` (step 6): run grids as background jobs (SPEC 6 already plans jobs) and keep fewer paths for scenario cells than for greeks; measure before optimising | M3 step 6 |

When a proposal is confirmed, move it to the decision log with the date.

---

## Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Yahoo changes or blocks the unofficial endpoint | Daily capture stops; M3 data gaps | Capture log checked weekly; failures exit non-zero; fixtures already saved; FRED for rates |
| Capture misses days (PC off) | Fewer P&L explain days | Task runs when available; any captured pair of consecutive days is enough for the demo |
| Scope too big for eight weeks | Late or shallow milestones | Build order puts the end-to-end demo first; stretch items stay parked; D-40 trims labelling |
| LLM output varies run to run | Flaky evals, noisy CI | Recorded responses on PRs; thresholds in cases; live nightly run |
| MC noise in greeks for exotics | Unstable risk numbers | Common random numbers; standard errors on every greek (D-22) |
| AWS bills | Unexpected cost | Smallest instance sizes; destroy after demo; budget alarm |
| Docs drift from the code | Confusion, wrong direction | Done checklist requires fixing docs in the same change; decision log is the tie-breaker |
