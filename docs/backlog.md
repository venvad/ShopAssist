# Backlog (post-v1)

Work deferred from v1, plus an optional interop milestone. None of it is built, except part of the judge calibration gate, as its row says.

## Deferred items

| Item | Planned scope | Current v1 behavior |
|---|---|---|
| **Token streaming** | Stream coordinator tokens (`answer.delta`, `answer.retracted`), `PreambleGuard` (40-char buffer), and `StreamingRedactor`. | Progress events stream live, then `output_guard` runs once and `answer.completed` delivers the final answer. |
| **Per-IP login limiting** | `TRUSTED_PROXY_CIDRS`, rightmost untrusted `X-Forwarded-For` parsing, UI header forwarding. | `/v1/auth/token` rate-limits per `username` only (10/min, in memory, at most 4,096 names per minute). |
| **Ingestion change detection** | Write a content hash into each Qdrant payload again (dropped while unused), read the existing ones, and skip re-embedding unchanged points on `--version N` re-runs. | Re-runs re-embed every accepted row (about 6 minutes and $0.09 for 1,000 products and 55,657 reviews) and upsert by deterministic point ID (no duplicates); Postgres `catalog.products` skips unchanged rows via `IS DISTINCT FROM`. |
| **Judge calibration gate** | `calibrate-judge` subcommand, human-labeled calibration set (Cohen's κ ≥ 0.65), then gate PRs on faithfulness. | `calibrate-judge` is built and 50 verdicts are labeled: κ 0.911 on rubric verdicts, so correctness is gated in `thresholds.yaml` on local runs; κ 0.635 on claim verdicts, just under the bar, so faithfulness is still reported only. Left: label more claims (the claim κ rests on 25 items and moved from 0.689 to 0.635 between two labeling passes), then gate faithfulness; and run generation in the PR workflow, which needs the catalog and the judge there. |
| **Nightly & forced-fallback evals** | Scheduled full eval workflow and routing/tool-calls runs with the Claude fallback group forced. | PR smoke runs `routing` and `tool_calls`; `make evals-full` is run manually. |
| **Full metrics & alarms set** | Emit remaining latency/error/guardrail/approval/SSE EMF metrics and alarms (turn p95, fallback rate, unhealthy hosts). | Emits `turn.duration_ms`, `turn.outcome`, `llm.cost_usd`, `llm.fallback`; alarms on 5xx > 2%, daily LLM cost, and failed turns (`turn.outcome` in `llm_unavailable`, `turn_timeout`, `internal` ≥ 3 in 5 min). |
| **ECS autoscaling** | CPU / ALB-request-per-target scaling on `ecs.tf` (also switch Service Connect to HTTP mode with `per_request_timeout_seconds = 0` before scaling API > 1 task). | Fixed `var.desired_count`. |
| **Cookie-backed UI login** | Persist the JWT across browser reloads via a cookie component (clearing on sign-out or `401`). | Token lives only in `st.session_state`; reloads require re-signing in (`?thread=` restores messages and pending approvals). |

*(A k6 load test against `LLM__FAKE=true` was dropped rather than deferred; see [`decisions.md`](decisions.md#infrastructure--operations).)*

## Retrieval scored on the agent's own queries

The rest of the eval overhaul is built (see [`decisions.md`](decisions.md#evals--observability)), and retrieval has a hand-labeled need-based set of 37 queries (`retrieval_needs.jsonl`). What this would still add: the search queries the qna agent actually wrote (the trajectories suite records them in `evals/out/search_queries.jsonl`) in place of phrases written for the set, and enough of them to tell the search modes apart, which 37 queries can't.

## Optional: interop adapters

Standalone, off-hot-path entrypoints in `src/shopassist/interop/` (not deployed to ECS in v1, run locally via a Compose `interop` profile):
- **MCP server** (`fastmcp`, streamable HTTP, port 8100): read-only tools (`search_products`, `search_reviews`, `check_availability`) reusing service methods and JWT auth.
- **A2A server** (`a2a-sdk`, port 8200): agent card (`/.well-known/agent-card.json`) exposing a `product-questions` skill backed by the `qna` worker subgraph, with JWT auth.
