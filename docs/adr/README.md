# Architecture decision records

One page per major decision: one that shapes a layer or is hard to undo. The
short form of every decision is in the
[decision log](../ARCHITECTURE.md#decision-log); an ADR holds the full context,
the options weighed, and the consequences.

The project owner writes the final ADRs in M4 (ARCHITECTURE §12, M4 step 2).
Name each file `NNNN-short-title.md` and use the template at the end.

## Planned

| ADR | Decision | Decision log | Status |
|---|---|---|---|
| 0001 | Six layers, imports only downwards; pure core enforced by tests | D-01, D-02, D-33 | To write |
| 0002 | The model never produces a number; number-check guardrail | D-03 | To write |
| 0003 | Human approval for every quote; the AI can never approve | D-04, D-31, D-35 | To write |
| 0004 | MCP tools call the HTTP API; own harness on the official SDK | D-05, D-06, D-36 | To write |
| 0005 | Daily raw option-chain capture | D-08, D-09 | To write |
| 0006 | Autocallable terms and seasoning | D-10, D-21 | To write |
| 0007 | Bump greeks with common random numbers and standard errors | D-22, D-41 | To write |
| 0008 | Eval gate on replayed model responses | D-25, D-26, D-44 | To write |
| 0009 | Model provider and routing: Claude API by default, Bedrock optional | D-28, D-29, D-34 | To write |
| 0010 | Lineage, idempotency and the quote lifecycle | D-31, D-37, D-43 | To write |
| 0011 | Storage: Postgres, plain SQL migrations, tests on two stores | D-30, D-32, D-33 | To write |
| 0012 | Market data: Treasury curve, parity forwards, cleaning, content-hashed snapshots | D-58 to D-63 | To write |
| 0013 | Volatility: SVI per expiry, arbitrage flagged, off-smile quotes | D-64 to D-67 | To write |
| 0014 | Dependency graph: keyed nodes, recorded edges, scenarios; thread safety deferred | D-69 to D-71 | To write |
| 0015 | Risk engine: synthetic book, greeks through graph bumps, sticky strike, ladders and grids | D-72 to D-75 | To write |

## Template

```markdown
# NNNN. Title

Status: Accepted (date) · Decision log: D-xx

## Context
What problem, which constraints, what the SPEC asks.

## Options
Two or three, each with what it costs.

## Decision
What was chosen, in one paragraph.

## Consequences
What becomes easier, what becomes harder, what to watch.
```
