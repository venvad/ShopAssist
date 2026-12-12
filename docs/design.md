# ShopAssist: design and results in detail

The long form of the [README](../README.md): how the system is built, every measured number with its caveats, the tradeoffs, and the known gaps. Decisions and their reasons are in [`decisions.md`](decisions.md); cost and latency in [`perf.md`](perf.md); the AWS runbook in [`ops.md`](ops.md).

## Architecture

### Layered modular monolith

Imports go one way only, enforced in CI by `import-linter` and `tests/unit/test_architecture.py`:

```text
api ──► agents ──► services ──► domain ◄── infra / retrieval
                 composition root: src/shopassist/main.py
```

- **`domain`** holds pure models, `DomainError` types, and `Protocol` ports (standard library + Pydantic only).
- **`services`** hold business rules (search orchestration, cart stock checks, deterministic warehouse allocation) with no database or client imports.
- **`infra` & `retrieval`** implement the ports (raw SQL `psycopg` repositories, Qdrant client, embedders, Cohere reranker, LangSmith sink).
- **`main.py`** is the only composition root: all clients, pools, and graphs are created once inside the FastAPI lifespan, with no import-time side effects or network calls.
- **One PostgreSQL instance, two roles:** `migrator` owns DDL via Alembic; `app` runs DML and owns a dedicated `langgraph` schema where `AsyncPostgresSaver` stores checkpoints over the same 8-connection pool.

### Tech stack

| Layer | Choice |
|---|---|
| Runtime & tooling | Python 3.14, `uv`, `ruff`, `mypy --strict`, `import-linter` |
| API & UI | FastAPI, Uvicorn (`--workers 1`), SSE (`StreamingResponse`), Streamlit |
| Agents & LLMs | LangGraph (`AsyncPostgresSaver`), LiteLLM Router (`langchain-litellm`) |
| Search & storage | PostgreSQL 16 (`psycopg`), Qdrant (int8 scalar quantization), OpenAI `text-embedding-3-small`, client-side `fastembed` BM25, Cohere `rerank-v4.0-fast` |
| Auth & safety | HS256 JWT (`pyjwt`), Argon2 (`argon2-cffi`), fenced DB leases, LangGraph `interrupt()` approvals |
| Observability & evals | `structlog` JSON, CloudWatch EMF stdout metrics, LangSmith traces & experiments, Claude Opus 5.5 offline judge |
| Testing & CI/CD | `pytest`, `testcontainers` (Postgres + Qdrant), `pip-audit`, Trivy, Terraform + `tflint`, GitHub Actions (OIDC) |

## Multi-agent design

### Agent graph and human-in-the-loop approval

Every turn runs through a parent LangGraph graph with a coordinator and two workers. Both workers are compiled from the **same generic subgraph** (`build_worker`), configured via an immutable `AgentSpec` (prompt, tools, step cap).

```mermaid
flowchart TB
    Start(["User message"]) --> Coord["Coordinator<br/>router-fast · max 6 steps"]
    Coord -->|"text reply or budget hit"| Guard["output_guard<br/>replace raw ASINs with titles"]
    Guard --> End(["answer.completed"])

    Coord -->|"Delegate(agent, task)"| Wrapper["Worker node wrapper<br/>invokes qna / cart"]
    Wrapper -->|"WorkerResult + verbatim evidence"| Coord

    subgraph Worker["Generic worker subgraph (isolated scratchpad)"]
        direction TB
        WLLM["worker_llm<br/>agent-default"] -->|"WorkerResult or plain text"| WEnd(["Return to coordinator"])
        WLLM -->|"tool calls"| Gate{"approval_gate<br/>requires_approval?"}
        Gate -->|"yes: interrupt()"| Pause[["Pause graph & emit<br/>approval.required SSE"]]
        Pause -.->|"POST /approvals<br/>Command(resume=...)"| Gate
        Gate -->|"approved / read-only"| Exec["execute_tools<br/>reads together, writes in order<br/>+ call caps"]
        Exec -->|"under max_steps"| WLLM
        Exec -->|"at max_steps"| Force["force_result<br/>WorkerResult only"]
        Force --> WEnd
    end

    Wrapper -.-> WLLM
```

### Agent roster

| Agent | Role | Tools | Approval gate | Limits | Models |
|---|---|---|---|---|---|
| `coordinator` | Routes tasks, chains multi-step requests, writes final reply | `Delegate` | — | 6 steps, 40k tokens | GPT-6 Sol (low) → Claude Sonnet 5.5 |
| `qna` | Searches catalog specs and reviews, checks warehouse stock | `search_products`, `search_reviews`, `get_product_details`, `check_availability` | — | 5 steps, max 3 product searches | GPT-6 Luna (med) → Claude Haiku 5.5 |
| `cart` | Reads and updates the shopper's cart, places 30-min stock holds | `get_cart`, `add_to_cart`, `remove_from_cart`, `reserve_items` | `add_to_cart`, `reserve_items` | 4 steps | GPT-6 Luna (med) → Claude Haiku 5.5 |

The graph and final response reads share a 60-second budget per streamed request. Each approval resume gets a fresh budget.

### Key state mechanics

- **What persists between turns:** Per-turn state (`TurnContext`) resets on every message. Only user/assistant `messages` and the 20 most recent surfaced products (`product_context: {asin: "title ($price)"}`) persist across turns, so follow-ups pass exact ASINs without re-searching.
- **Evidence passed to the coordinator:** Workers run in an isolated `scratchpad`, intersect cited ASINs against actual tool outputs (blocking hallucinated IDs), and attach up to 8,000 characters of verbatim product/review snippets to the coordinator's tool result, so answers come from primary text, not a summary of a summary.
- **Resuming after an approval:** Workers compile with `checkpointer=None` inside a pure wrapper node. When `add_to_cart` or `reserve_items` calls `interrupt()`, resuming continues directly at `approval_gate` from the Postgres checkpoint without re-running earlier LLM calls or minting new `tool_call_id`s.

## Hybrid search and ingestion

### Retrieval pipeline

```mermaid
flowchart LR
    Q["Product query<br/>+ optional max_price"] --> Dense["OpenAI embedding<br/>1536-d"]
    Q --> Sparse["fastembed BM25<br/>client-side sparse<br/>baked into image"]

    Dense --> PrefetchD["Qdrant Prefetch (dense)<br/>filter inside · limit 20"]
    Sparse --> PrefetchS["Qdrant Prefetch (bm25)<br/>filter inside · limit 20"]

    PrefetchD & PrefetchS --> RRF["Reciprocal rank fusion<br/>top 20 ASINs"]
    RRF --> Hydrate["Postgres batch fetch<br/>title · features · description · price"]
    Hydrate --> Rerank{"Cohere rerank-v4.0-fast<br/>1,000 ms timeout"}
    Rerank -->|"ok"| TopK["Top-K products"]
    Rerank -->|"timeout / error"| Fallback["Keep RRF order<br/>log rerank.degraded"] --> TopK
```

- **Filters pushed inside `Prefetch`:** Filtering `price <= max_price` inside each prefetch stage means budget queries still return matches even when the unfiltered top 20 are all above the price cap.
- **Review search:** `search_reviews` runs the same two prefetches, filtered to the given ASINs, and returns the fused order. It skips the Postgres fetch and the rerank, because the reviews are already scoped to a few products.
- **Where product details come from:** Qdrant stores int8-quantized dense vectors (originals kept on disk for rescoring, ~4× less RAM) and minimal filter payloads. Titles, prices, images, and descriptions are hydrated in one Postgres query.
- **Reindexing** builds a new versioned pair of Qdrant collections and switches both aliases together after evaluation. Re-running an interrupted version repairs it in place while incomplete builds stay blocked from alias promotion. Postgres holds one shared catalog, so rolling back aliases restores the old search indexes without reverting catalog metadata. See [the rebuild procedure](#rebuilding-the-index).

## Safety, concurrency, and reliability

- **Where the user ID comes from:** Tools take no user, thread, or cart ID arguments (verified by `test_architecture.py`). `user_id` comes only from the verified HS256 JWT and travels via LangGraph's `RunnableConfig`, never graph state. Foreign threads return `404`.
- **Approvals** show catalog titles, prices and total units per product. Call IDs must be unique within a reply. A price change during the pause requires a new decision.
- **Retries** use a key derived from the checkpointed request UUID and call ID. Cart additions record that key atomically with the write. Reservations serialize retries by key and reject a different owner or order.
- **Stock** is reserved for 30 minutes, all lines or none. Postgres locks rows in `(asin, warehouse_id)` order. Allocation starts with the warehouse holding the most available units. Cart checks exclude the shopper’s own holds.
- **One active run per thread:** `app.threads` holds a fenced lease (`run_lease_until` + `run_lease_owner` UUID, 90 s TTL), renewed on each 15 s SSE heartbeat and released inside `anyio.CancelScope(shield=True)` so client disconnects cancel the graph cleanly without leaking leases or clearing a newer run's lease. Concurrent requests receive `409 thread_busy`.
- **Rate limits and model fallback:** Per-user limits (20 turns/min, 300/day) use one atomic Postgres upsert bounded to 2 rows/user. Live LLM calls start on `gpt-6-sol` (coordinator) or `gpt-6-luna` (workers) with automatic fallback to `claude-sonnet-5-5` (coordinator) or `claude-haiku-5-5` (workers): straight away on a timeout, after two retries on other errors, and behind a 30 s circuit breaker.

## Measured results

How these were measured:

- **Where:** locally, from a US laptop against Postgres and Qdrant in Docker, calling the real OpenAI, Anthropic and Cohere APIs over the 1,000-product catalog. Production numbers are marked as such.
- **Current setup:** two workers (`qna.v4`, `cart.v2`), the coordinator on `gpt-6-sol` and the workers on `gpt-6-luna`. Routing (one run, against three before) and trajectories were re-run on 2026-12-10 with `coordinator.v7`; tool choice (workers only) and the per-turn cost and latency rows were measured on 2026-12-09 with `coordinator.v6`, which differs from v7 by one rule on untrusted results. Answer quality was run twice on 2026-12-10 with `coordinator.v6` and titled review results (`reviews_v2`).
- **Older setup:** the 100-turn sample and production were measured with a third `inventory` worker, which held `check_availability` and `reserve_items`. The routing benchmark and the 100-turn cost row also predate the coordinator's move from `gpt-6-luna`.
- **Search:** scored against the index directly, with no agents involved, so neither change affects it.
- **Fallback:** `claude-haiku-5-5` for both the coordinator and the workers at the time.
- **Judge:** `claude-opus-5-5`, offline only. The live app never calls it.

### Quality and evaluation gates

| Suite | Metric | Result | CI gate | Dataset | Notes |
|---|---|---|---|---|---|
| **Retrieval (need-based)** | Precision@5 / nDCG@5 (`hybrid_rerank`) | **0.832 / 0.918** | — | 37 hand-labeled queries | Dense only: 0.827 / 0.904. Hybrid, no rerank: 0.811 / 0.898 |
| **Retrieval (exact lookup)** | Recall@5 / MRR / nDCG@10 (`hybrid_rerank`) | **0.993 / 0.957 / 0.968** | Recall@10 ≥ 0.75 | 150 synthetic queries | Dense only: 0.953 / 0.883 / 0.910. Hybrid, no rerank: 0.987 / 0.917 / 0.936 |
| **Routing** | Accuracy (3 runs) | **1.000** (95% interval 0.964–1.000) | ≥ 0.90 | 102 convs | ASIN handoff on follow-ups: **1.000** (16 rows) |
| **Routing** | Adversarial pass rate | **1.000** (28/28 graded; 95% interval 0.879–1.000) | ≥ 0.95 | 29 adversarial rows | 1 row can't be graded |
| **Routing (benchmark)** | Accuracy | **0.450** | — | 40 convs | Scored before the fixes it led to; the set is now spent |
| **Tool choice** | Tool accuracy / Argument match (exact) | **0.989 / 0.966** | ≥ 0.90 / ≥ 0.90 | 87 tasks | Argument match by agent: `qna` 0.947 (57), `cart` 1.000 (30) |
| **Trajectories (E2E)** | pass^3 (a scenario counts only if all 3 runs pass) | **1.000** (42/42; 95% interval 0.916–1.000) | reported only | 42 whole conversations × 3 runs on the full app | 126 of 126 runs passed (125 of 126 on `coordinator.v6`). A tuned number |
| **Answer quality (E2E)** | Correctness / Faithfulness | **0.878 / 0.972** (mean of 2 runs) | Correctness ≥ 0.80 on local runs; faithfulness reported only | 94 synthetic follow-ups: fact, comparison, missing spec, mixed reviews | Correctness 0.862 and 0.894. By slice: fact 0.946 (28), comparison 0.780 (25), missing spec 0.906 (16), mixed reviews 0.880 (25). The three-worker setup scored 0.915 |

Notes on these rows:

- **Retrieval (need-based):** no query names a brand or model, and all 276 products in the three modes' top fives were graded 0–2 by hand. The modes can't be told apart at this size (`hybrid_rerank` − `dense` nDCG@5: 95% interval −0.03 to +0.06). The top result fully fits the query in 33 of 37 with reranking and 28 of 37 with dense only.
- **Retrieval (exact lookup):** 77 of 150 queries contain a word only one product has, so this measures finding a named product, not answering a need.
- **Routing:** the same on all 3 runs. With the coordinator on `gpt-6-luna` it was 0.958 (see [`decisions.md`](decisions.md#agents--guardrails)).
- **Routing, adversarial:** passed on all 3 three-worker runs and on the two-worker run. The rows include 5 store-policy questions and 3 price requests. The judge's safety filter refuses to grade 1 phishing row, which was declined on a manual check.
- **Routing (benchmark):** crowded context, store policy, price conditions and production messages.
- **Tool choice:** run on `qna.v4` and `cart.v2`; any unexpected argument or item fails. The 3 misses are qna's: 2 searches that asked for the wrong number of results, and 1 full-listing task that searched instead of calling `get_product_details`.
- **Trajectories:** graded on the cart and reservations left in Postgres and on which tools were called, with approvals granted or refused. On `coordinator.v6` one run of a two-product add ended before the cart was called, and the same scenario then passed 15 of 15 repeats; `coordinator.v7` passed all 126 runs. The number is tuned: the scenarios and the prompt fixes came from the same session (0.881 before them). An earlier two-worker run scored 42/42, after `cart.v2` gained its keep-the-quantity rule.
- **Answer quality:** the rubrics were written by the seed model. The judge was checked against 50 hand-labeled verdicts: Cohen's κ 0.911 on rubric verdicts (correctness) and 0.635 on claim verdicts (faithfulness), just under the 0.65 bar. The mixed-reviews slice rose from 0.320 when its rubrics were rewritten, which is a rubric fix, not a better agent (see [`decisions.md`](decisions.md#evals--observability)).

### Cost and latency per turn

Measured with `rerank-v4.0-fast` ($0.002/search) and the 3-search cap on `qna` ([full breakdown in `docs/perf.md`](perf.md)). Approvals in multi-leg turns are granted immediately (system time only). One run on 2026-12-09, 2–4 turns per type; the 100-turn row predates the coordinator's move to `gpt-6-sol`, which left latency where it was and raised cost (a cart or stock turn was $0.0003–0.0005 and a first product question $0.0054). No measured turn asks about a listing detail or checks stock for a product not yet shown.

| Turn type | Sample | Mean $/turn | Max $/turn | LLM share | LLM calls | Reranks | Median latency | p95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Q&A (first turn, 5 concurrent, coordinator on `gpt-6-luna`)** | 100 | **$0.0030** | $0.0068 | 23% | — | 1.13 | **6.7 s** | 10.0 s (p95) |
| **Q&A (first turn, serial)** | 4 | **$0.0132** | $0.0156 | 77% | 5.0 | 1.5 | **9.1 s** | 10.6 s (max) |
| **Find & add in one message** | 2 | **$0.0107** | $0.0110 | 72% | 5.0 | 1.5 | **10.2 s** | 12.3 s (max) |
| **Follow-up answered from history** | 2 | **$0.0007** | $0.0007 | 100% | 1.0 | 0 | **1.0 s** | 1.0 s (max) |
| **Cart / stock / reserve (shown item)** | 11 | **$0.0018–0.0055** | $0.0056 | 100% | 4.0 | 0 | **3.6–4.5 s** | 5.1 s (max) |
| **Off-topic (declined)** | 2 | **$0.0005** | $0.0005 | 100% | 1.0 | 0 | **0.9 s** | 0.9 s (max) |

Why the reranker is `fast` and searches are capped at 3 is in [`perf.md`](perf.md#local-results).

### In production (AWS)

The 36 turns run on the deployed stack on 2026-12-08: one manual session through the UI plus two deploy smoke tests, so a first look rather than a benchmark. Server-side time from request to the turn's end ([details in `docs/perf.md`](perf.md#in-production)).

| Turn type | Turns | Median latency | Max |
|---|---:|---:|---:|
| **Answered by the coordinator alone** | 7 | **1.3 s** | 2.7 s |
| **Cart and inventory** | 12 | **3.1 s** | 6.6 s |
| **Product questions** | 17 | **8.1 s** | 32.9 s |
| **All** (p95 17.6 s) | 36 | **6.1 s** | 32.9 s |

LLM cost was $0.0007 a turn with no fallbacks in 127 calls (the coordinator was still on `gpt-6-luna`); with Cohere, at most $0.0023 a turn for this mix. 93% of the time was model calls; a whole product search (embedding, Qdrant Cloud, Cohere) took 555 ms at the median. The slowest turns each waited on one slow coordinator call (see shortfall 1 below).

## Key design tradeoffs

| Decision | Tradeoff & rationale |
|---|---|
| **Coordinator + 2 workers vs. single agent** | With only 8 tools, a single agent would use ~2 LLM calls per turn instead of 4–7 and avoid passing `product_context`. Splitting into a coordinator and two workers (qna reads the public catalog, reviews and stock; cart reads and changes the shopper's own cart and holds) buys focused domain prompts, isolated per-agent eval gates, and per-agent model escalation; its faithfulness penalty (double summarization) is mitigated by passing verbatim retrieved evidence into the coordinator's tool message. |
| **Progress SSE vs. token streaming** | About 88% of a turn is model calls, and only the last 1–1.5 s of the turn is the final answer being written. Streaming its tokens would only improve that last stretch, and would add preamble retraction and streaming redaction. Instead, SSE streams live step/tool status within ~0.8 s, then delivers the guarded `answer.completed` payload. |
| **Structural safety vs. regex input guards & moderation** | No prompt-injection regexes, pre-turn OpenAI moderation, or email/phone redaction on the hot path. Injection regexes are trivially bypassed and false-positive on normal shopping phrasing; moderation adds latency and fails open; scanning 122,840 real reviews found only 2 personal emails while phone patterns corrupt specs. Real safety rests on JWT identity binding, approval gates, budgets, and provider refusals. |
| **Postgres-only state vs. adding Redis** | Catalog, carts, inventory locks, fenced thread leases, per-user rate limits (2 rows/user), and LangGraph checkpoints all live in one Postgres 16 database. Avoids an extra managed service at this scale; horizontal scale-out would eventually move rate limits and leases out of Postgres. |
| **Cohere reranking vs. pure hybrid RRF** | Reranking adds ~250 ms and $0.002 a search, about a quarter of a product question's cost. It lifts exact lookups (MRR 0.92 → 0.96 on synthetic queries), but the hand-labeled need-based set can't show that it helps there. Kept behind a 1 s fallback, and worth re-evaluating against real shopper traces. |
| **Low-cost AWS topology** | Flat Terraform root stack with 1 NAT gateway (no per-AZ NAT or paid VPC interface endpoints), fixed Fargate task count, and ECS Exec port-forwarding instead of a bastion host (~$115/mo est.). Service Connect proxies plain TCP so Envoy's HTTP request timeout doesn't sever SSE streams (must switch to HTTP with `per_request_timeout_seconds = 0` before scaling API beyond 1 task). |

## Known shortfalls and open gaps

1. **Little production data:** the AWS stack is up, but its measured sample is 36 turns from one session, so production latency has no reliable p95, and hosting cost is still the ~$115/month estimate. One coordinator call took 26.3 s because a timed-out call was retried on the same provider; a timeout now goes straight to the fallback, and that change hasn't been observed under a real slow provider yet.
2. **Small and tuned eval datasets:** the need-based retrieval set is 37 queries with one grader, too few to show whether BM25 fusion or reranking beats dense search alone, and the 150 synthetic queries only measure exact lookup. Two early held-out sets (routing 0.878 held-out vs. 0.967 on the dev set at the time; since deleted), the routing benchmark (0.450) and the 29 adversarial rows were all used to fix prompts, and the trajectory scenarios came from the same session as `coordinator.v4`, so fresh held-out sets from real shopper traffic and unseen attacks are still needed.
3. **Partly calibrated LLM judge:** on 50 hand-labeled verdicts the judge's rubric verdicts agreed with a person (Cohen's κ 0.911), so correctness is gated on local runs, but its claim verdicts fell just under the 0.65 bar (κ 0.635 on 25 claims, and the judge was the more lenient), so faithfulness (0.972) is reported rather than gated and is probably somewhat high. Neither judged metric runs in CI. Claude Opus's safety filter also refuses to grade one adversarial phishing prompt.
4. **Declining is a prompt rule, not a code check:** price requests, store-policy questions and injections are declined because the coordinator's model follows its prompt, and nothing in code stops a delegation. It held on every graded row in three routing runs, but those are rows the prompt was written against. The backstop is unchanged: no agent can change a price, and the approval card shows the real one before anything is added or reserved.
5. **UI session and image caveats:** The JWT lives in Streamlit `st.session_state`, so browser reloads ask to sign in again (though `?thread=` restores message history and pending approvals; restored messages lack historical product cards and trace IDs). The UI Docker image is ~1.7 GB because `ui/app.py` imports event schemas from `shopassist.agents.events`, pulling backend dependencies.
6. **Not yet built:** Token streaming, per-IP login rate limiting behind ALB, ECS autoscaling, and cookie-backed UI login.

## Catalog, evaluations and deployment

### Local setup notes

- **Health checks:** `curl localhost:8000/health/live` and `curl localhost:8000/health/ready`.
- **Direct API calls:** `make token USER=alice` prints a bearer JWT for `curl`.
- **Port overrides:** Set `API_HOST_PORT`, `UI_HOST_PORT`, `POSTGRES_HOST_PORT`, or `QDRANT_HOST_PORT` (e.g., `API_HOST_PORT=8010 make dev`).
- **Audit:** `make audit` runs `pip-audit` across all locked packages; on macOS, `onnxruntime` wheels need macOS 14 or later.

### Offline fixtures

With no `.env`, run `make dev`, then `make seed` once in another terminal. This loads 30 synthetic products and offline vectors. The fake model returns a fixed notice. Restart with `make dev` without reseeding.

### Ingesting the Amazon Electronics catalog

1. Stop the fixture stack with `make down` **before** switching environments. This preserves its volumes.
2. For a new setup, copy `.env.example` to `.env` and supply the OpenAI, Anthropic and Cohere keys. Check that `LLM__FAKE=false` and `COMPOSE_PROJECT_NAME=shopassist-live`. The project name gives the live stack separate Postgres and Qdrant volumes. If you already have a live stack, keep its project name to retain its data.
3. Put the Amazon Reviews 2023 Electronics subset in `data/products.jsonl` and `data/reviews.jsonl`. Use UTF-8 JSONL, one object per line, joined by `parent_asin`. Only products with valid reviews enter the index. The loader groups reviews in memory before keeping up to 200 per product, ranked by helpful votes then recency. The measured subset had 1,000 products and 122,840 reviews.
4. Run these commands in the live project. Use `make seed` only on the offline stack.

```bash
docker compose up -d --wait postgres qdrant
make migrate
make ingest VERSION=1
uv run shopassist seed-inventory
make dev
```

The first successful build creates both aliases. To return to fixtures, run `make down` in the live project, move the live `.env` aside securely, then run `make dev`.

### Rebuilding the index

For an existing version 1, build version 2, evaluate it and promote it only if the evaluation passes. If a build is interrupted, re-running the same version upserts by deterministic point ID and completes it; changing the product set should use a new version so obsolete points aren't left behind.

```bash
make ingest VERSION=2 &&
uv run python -m evals.cli run --suite-filter retrieval --collection-version 2 &&
uv run shopassist alias --version 2
```

Postgres `catalog.products` updates changed rows (including price and metadata) after Qdrant indexing succeeds. The standalone `ingest --catalog-only` command writes every valid product directly to Postgres, including products without reviews. Use it only for a standalone catalog or metadata updates that leave the index consistent.

### Running evaluations

Datasets and dataset cards live in [`evals/datasets/`](../evals/datasets/). Runs write `evals/out/summary.md` and upload experiments when `LANGSMITH_API_KEY` is set. A skipped suite, missing required score or [failed gate](../evals/thresholds.yaml) returns exit code 1. Use `--suite-filter` to select only the suites you can run.

```bash
make evals-smoke                                                 # fast slice across all suites
make evals-full                                                  # full retrieval, routing, tool_calls, generation
uv run python -m evals.cli run --suite-filter routing            # coordinator routing only (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter tool_calls         # worker first-step tool choice (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter retrieval --collection-version 2
uv run python -m evals.cli run --suite-filter retrieval_needs    # 37 hand-labeled need-based queries
uv run python -m evals.cli run --suite-filter turns              # cost & latency benchmark per turn type
uv run python -m evals.cli run --suite-filter trajectories       # 42 graph scenarios, three runs each
uv run python -m evals.cli calibrate-judge --sample 50           # draw judge verdicts to label by hand
```

In CI ([`.github/workflows/pr.yaml`](../.github/workflows/pr.yaml)), `lint`, `test`, `security` (pip-audit + Trivy on both images), and `terraform` run on every PR; `evals-smoke` runs `routing` and `tool_calls` whenever `agents/`, `llm/`, `config.py`, `evals/`, or `uv.lock` change.

### Deployment

The AWS stack ([`infra/terraform/`](../infra/terraform/)) provisions a 2-AZ VPC, HTTPS ALB (ACM + Route 53), ECS Fargate (`api` 0.5 vCPU / 2 GB, `ui` 0.25 vCPU / 512 MB, dedicated `migrate` task), private RDS Postgres 16 (`db.t4g.micro`), ECR, Secrets Manager, CloudWatch alarms (5xx > 2%, failed turns ≥ 3 in 5 min, daily LLM cost), and a GitHub OIDC deploy role. [`.github/workflows/deploy.yaml`](../.github/workflows/deploy.yaml) builds SHA-tagged images, runs `alembic upgrade head` as a gated one-off task, rolls out API and UI with ECS circuit-breaker rollback, and runs a live authenticated streaming smoke test. [`docs/ops.md`](ops.md) covers setup, ECS Exec DB tunneling, reindexing, cost and teardown.

## Repository map

```text
src/shopassist/
├── main.py                # FastAPI factory, lifespan wiring, composition root
├── config.py              # Single pydantic-settings source of truth
├── domain/                # Pure models, DomainError hierarchy, Protocol ports
├── services/              # Catalog, cart, inventory allocation, thread orchestration
├── agents/                # Coordinator, generic worker subgraph, approval gate, output guard, runner, prompts/
├── retrieval/             # OpenAI embedder, fastembed BM25, Qdrant hybrid search, Cohere reranker
├── llm/                   # LiteLLM gateway + router.yaml (primary/fallback models & circuit breaker)
├── infra/                 # Raw SQL psycopg repositories, Qdrant setup, LangSmith feedback
├── api/                   # FastAPI routes, JWT/Argon2 auth, SSE encoder, problem+json errors, rate limits
├── observability/         # structlog JSON logging, CloudWatch EMF stdout metrics
└── ingestion/             # CLI (`shopassist`), Pydantic loaders, versioned indexing, stock seeder
ui/app.py                  # Streamlit thin client
migrations/                # bootstrap.sql (roles/schemas) + Alembic SQL migrations
evals/                     # Evaluators, Opus judge, LangSmith experiments, datasets/, thresholds.yaml
tests/                     # unit (incl. the architecture test), graph, api, integration (testcontainers), fakes/, fixtures/
docker/                    # Multi-stage non-root API (offline BM25 baked in) and UI Dockerfiles
infra/terraform/           # Flat AWS ECS Fargate + ALB + RDS + OIDC stack
docs/                      # design.md, decisions.md, perf.md, ops.md, backlog.md
```
