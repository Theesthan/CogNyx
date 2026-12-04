# CogNyx: the umbrella and its three tracks

Three worktrees, three branches, three Sonnet subagents, merged into `main` at the end. This file
is the contract between them. A track may create and edit only the files listed under **owns**.
Touching another track's file is the one thing that breaks the merge.

## U0: the umbrella (maintainer, on `main`, before any track starts)

U0 exists so the tracks never have to agree on anything mid-flight. It ships a working but thin
end-to-end path: a request enters, a no-op cache misses, a no-op router sends it to the strong
model, a real ledger row is written, a response comes back.

**U0 freezes, and nobody may change without the maintainer's approval:**

| Artifact | What it fixes |
|---|---|
| `backend/app/schemas.py` | request, response, chunk, attempt, route decision, cache verdict, typed error |
| `backend/app/providers/base.py` | `ProviderAdapter.generate / stream / health / estimate_cost`, `CompletionResult` |
| `backend/app/analytics/ledger.py` | the attempt row (PRD section 5 field list, plus `harness_overhead_tokens` per ADR 0001) and `write_attempt` |
| `backend/app/cache/__init__.py` | the `CacheBackend` protocol plus a no-op default |
| `backend/app/router/__init__.py` | the `Router` protocol plus a direct-to-strong default |
| `backend/app/cascade/__init__.py` | the `Cascade` protocol plus a strong-only default |
| `backend/app/main.py` | app construction and dependency wiring; includes three routers and nothing else |
| `data/manifests/run.json` | model IDs and revisions, price table version, seeds, hardware, `execution_mode` |

U0 also ships `providers/replay.py`, `providers/claude_cli.py` (ADR 0001), `config.py`,
`api/health.py`, `pyproject.toml`, `uv.lock`, `Makefile`, `.github/workflows/ci.yml`, and
`backend/tests/conftest.py` plus `test_contracts.py`.

The three seam protocols are why the tracks are independent: track A wires the request path
against the protocols, track B fills in the real router and cascade behind them, and neither waits
for the other.

## Track A: API surface and cache (J01 + J02), branch `slice/a-api-cache`

**Owns:** `backend/app/api/chat.py` · `backend/app/cache/{exact,semantic,guard,keys}.py` ·
`backend/tests/test_sdk.py` · `backend/tests/test_cache_isolation.py` ·
`scripts/gen_cache_pairs.py` · `data/fixtures/cache_pairs/`

**Delivers:** the supported `POST /v1/chat/completions` subset, non-stream and SSE, deadlines,
typed 400/401/403/413/429/502/503/504, explicit rejection of tools, multimodal, `n>1` and
unsupported schema fields. Then the exact cache (canonical SHA-256 key including tenant and
authorization scope) and the guarded semantic cache: ONNX MiniLM embeddings, in-memory exact
cosine, the entity extractor, and bidirectional NLI entailment on **every** candidate above the
retrieval threshold with no high-cosine bypass.

**Exit evidence:** G1 (contract fixtures pass both modes, unsupported params rejected), G2 (zero
cross-tenant hits), G3 (0 false hits over 100 or more held-out negative pairs, with paraphrase
recall, denominators and CIs reported).

## Track B: router and cascade (J03 + J04), branch `slice/b-router-cascade`

**Owns:** `backend/app/router/{features,classifier,calibration}.py` ·
`backend/app/cascade/{engine,validators,judge}.py` · `backend/tests/test_router.py` ·
`backend/tests/test_cascade.py` · `scripts/{collect_pairs,train_router,benchmark_router}.py` ·
`data/splits/` · `artifacts/router/`

**Delivers:** the 18 deterministic features (pure, no I/O, versioned regex and tokenizer), honest
pair labels collected through the `claude_cli` adapter, the baselines (constant, token-length,
logistic), LightGBM, Platt calibration, grouped splits with no near-duplicate leakage, and the
routing policy with its reason codes. Then the buffered draft, the deterministic hard validators
(JSON Schema, required fields and types, formatting and length, Python syntax on request), the
conservative judge interface with abstention, escalation, and final re-validation of whatever the
strong model returned.

**Exit evidence:** G6 (warm p95 for features plus predict, excluding embedding, NLI and provider),
calibration and baseline comparison tables, G7 (structured responses schema-compliant, failures
counted as quality failures), and accept / escalate / timeout / reject traces.

## Track C: economics, operations and dashboard (J05 + J06), branch `slice/c-economics-ops`

**Owns:** `backend/app/auth.py` · `backend/app/policies.py` · `backend/app/api/admin.py` ·
`backend/app/analytics/{metrics,reports}.py` · `backend/tests/test_faults.py` ·
`scripts/{load_test,self_evaluation}.py` · `frontend/` · `compose.yaml` · `Dockerfile` ·
`docs/runbook.md`

**Delivers:** scoped API keys and tenant isolation, per-tenant rate and token quotas, body and
context and output size caps, budget caps with conservative reservations, the circuit breaker,
`GET /api/metrics/summary` and `GET /api/traces/{request_id}`, OpenTelemetry spans per stage and
attempt, low-cardinality Prometheus metrics, the two-column cost report from ADR 0001, the fault
suite (timeout, 429, 5xx, malformed provider JSON, cancelled stream, worker failure), the load
harness at concurrency 1/10/25, `self_evaluation.py`, and the static dashboard (plain HTML plus ES modules plus hand-rolled SVG, zero
`node_modules`): cascade
inspector, metrics summary with denominators, route distribution, honest empty states.

**Exit evidence:** G5 as a two-column pilot, G8 (clean errors and cancellation, no isolation
leaks, no unbounded queues, published latency and throughput), `/cost-audit` passes.

## Rules every track follows

1. **TDD.** Write the failing test, run it, paste the RED output, implement, paste the GREEN
   output. No production code without a test that failed first.
2. **Read `CLAUDE.md` and the four files in `.claude/rules/` before writing anything.** The prime
   directives are not negotiable: no unverified output, no simulated result labeled live, fail
   closed, no unmeasured number, tenant isolation, every attempt costs.
3. **Stay inside your owned files.** If you believe you need a frozen contract changed, stop and
   report it instead of changing it.
4. **Do not spawn subagents.**
5. **Commit in your own worktree** with conventional messages, no attribution lines, no em dashes.
6. Run `ruff check`, `mypy` and `pytest` before reporting done. Report what actually failed if
   something failed. A reported FAIL is acceptable; a quiet pass is not.

## Merge

The maintainer merges A, then B, then C into `main`, running the full suite after each merge, then
runs `/verify-gates` and the staff-engineer review on the combined diff. Worktrees are removed
only after `main` is green.
