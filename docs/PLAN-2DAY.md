# CogNyx: 2-day umbrella plan (Dec 4 15:00 IST to Dec 6)

Scope amendment to `docs/PRD.md`. The PRD scopes P0 (J01 to J06) over 8 days. This plan is what
fits in 2 days without faking a result. Everything cut is listed, not quietly dropped.

## 0. Machine reality (measured, 2026-12-04)

| Fact | Value | Consequence |
|---|---|---|
| CPU | i5-1235U, 10 cores / 12 threads | CPU inference is slow, fine for embeddings, not for a 7B |
| RAM | 15.7 GB | enough |
| GPU | MX550, 2 GB VRAM | unusable for an LLM |
| Free disk on C: | **4.1 GB** | one 7B Q4 is ~4.5 GB: it does not fit |
| Ollama | not installed | no local LLM runtime today |
| Toolchain | Python 3.12.10, uv 0.11, Node 24, Docker 29 | ready |

Two decisions follow:

1. **The pair runs through the local Claude Code CLI** on the maintainer's own subscription:
   `claude-haiku-5-5` small, `claude-sonnet-5-5` strong, zero API key. The replay adapter covers
   CI and the offline demo. A local weights pair is not physically possible on 4.1 GB of free
   disk. The CLI's measured behaviour and its consequences for G5 and for latency are recorded in
   `docs/adr/0001-claude-cli-as-provider.md`: ~19.6k input tokens of non-cacheable harness
   preamble per call and ~21 s of boot per call, so cost is reported in two columns (as metered,
   and modeled per-token with the preamble excluded) and live end-to-end latency is never
   published as gateway latency.
2. **No PyTorch.** The embedding model and the NLI cross-encoder run on `onnxruntime` with
   quantized weights (MiniLM ~90 MB, nli-deberta-v3-xsmall ~70 MB) instead of a 2.5 GB torch tree.
   This is a disk and cold-start decision, not the J08 ONNX optimization experiment, and it is
   recorded as such.

## 1. The umbrella

The umbrella is a thin end-to-end skeleton plus four frozen contracts. It goes up first, alone.
Then the slices hang off it and can be built in parallel without colliding.

**Frozen contracts (U0 exit, change only with the user's approval):**

- `backend/app/schemas.py`: request, response, attempt, route decision, cache verdict, error.
- `backend/app/providers/base.py`: `ProviderAdapter.generate / stream / health / estimate_cost`
  and the normalized `CompletionResult`.
- `backend/app/analytics/ledger.py`: the attempt row (PRD section 5 field list, verbatim).
- `data/manifests/run.json`: model IDs and revisions, price table version, seeds, hardware,
  `execution_mode`, artifact hashes.

A contract change after U0 stops every slice. That is the one failure mode of this method.

## 2. Day 1 (Dec 4 evening to Dec 5 midday)

| Track | Work | Exit evidence |
|---|---|---|
| U0 | contracts, replay adapter, exact-cache-less happy path, `/health`, `/v1/models`, ledger table, uv lock, ruff+mypy+pytest in CI, Dockerfile | `pytest` green, one replay completion end to end, manifest written, contracts tagged |
| J01 | `POST /v1/chat/completions` non-stream and SSE, deadlines, typed 400/401/413/429/502/503/504, unsupported-param rejection | SDK contract fixtures pass both modes (G1) |
| J02 | exact key canonicalization, eligibility gate (pre-lookup and pre-write), ONNX MiniLM index with in-memory cosine, entity extractor, bidirectional NLI guard | adversarial suite runs: 100+ negatives, 50+ paraphrases, 0 false hits (G2, G3) |
| J03a | the 18 features, pure and tested; label-collection script launched against the live pair | 18 feature unit tests green; pair-collection running |
| J05a | ledger writes on every attempt, price table, `GET /api/metrics/summary`, `GET /api/traces/{id}` | `/cost-audit` passes on replay traffic |

The label-collection run starts as early as possible on Day 1 because it is the only wall-clock
dependency that cannot be parallelized away.

## 3. Day 2 (Dec 5 midday to Dec 6)

| Track | Work | Exit evidence |
|---|---|---|
| J03b | baselines (constant, token-length, logistic), LightGBM, Platt calibration, grouped splits | PR-AUC, AUROC, Brier, ECE, risk-coverage; router p95 (G6) |
| J04 | buffered draft, JSON Schema and format and syntax validators, conservative judge interface with abstention, escalation, final re-validation | accept / escalate / timeout / reject traces; schema compliance (G7) |
| J05b | OTel spans per stage and attempt, Prometheus metrics, Next.js dashboard: cascade inspector, metrics summary with denominators, route distribution | dashboard reads live and replay, empty states correct |
| J06 | scoped API keys, per-tenant rate and token quotas, budget caps with reservations, circuit breaker, fault tests, load at concurrency 1/10/25 | fault and isolation tests pass, measured latency and throughput published (G8) |
| Eval | frozen held-out set, strong-only and small-only and heuristic baselines, ablation table, `self_evaluation.py` | `reports/` written with n, mode and CIs (G4, G5 as a labeled pilot) |
| Ship | README with only measured numbers, ADRs, runbook, 90-second demo capture | demo shows cache hit, safe cache rejection, accepted draft, escalation |

## 4. What is cut, and why

| Cut | PRD ref | Reason |
|---|---|---|
| Trained DeBERTa judge | J07, P1 | needs independent labeled drafts plus training time; the P0 judge interface is deterministic validators plus abstention, which the PRD explicitly allows |
| ONNX versus torch comparison | J08 | there is no torch baseline to compare against on this disk |
| HDBSCAN/UMAP clusters, drift | J09, P1 | out of scope for P0 |
| Pareto explorer (`POST /api/simulate-pareto`) | J08, P1 | replaced by a static offline threshold sweep in `reports/pareto.csv` if time allows |
| Qdrant | J02 | in-memory exact cosine is the PRD's own MVP option; no recall claim is made for HNSW |
| Held-out set 200 prompts | section 6 | reduced to 120 (30 each QA, code, math, JSON), labeled as reduced, CIs widen accordingly |
| Training pairs 500+ | J03 | reduced to a pilot set sized by the API budget, which J03 explicitly permits as "a smaller explicitly labeled pilot with conservative rules, not a fabricated ML result" |
| Concurrency 50 and 100 | G8 | 1/10/25 only; the machine is a 15 W laptop CPU and the provider has quotas |
| MLflow | J06 | a versioned JSON manifest, which the PRD already makes the mandatory path |

**Not cut, under any time pressure:** the cost ledger, the cache isolation and adversarial suites,
deadline handling, the typed error contract, and the honesty of every reported number.

## 5. Gate reachability in 2 days

| Gate | Reachable | Note |
|---|---|---|
| G1 SDK contract | yes | fixtures, no model needed |
| G2 security and isolation | yes | adversarial, no model needed |
| G3 cache false hits | yes | authored pair set, held-out groups |
| G4 quality retention | pilot only | small n, wide CIs, labeled a pilot; outputs are real (ADR 0001) |
| G5 cost reduction | pilot only, two columns | as metered through the CLI harness, and modeled per-token with the preamble excluded (ADR 0001) |
| G6 router overhead | yes | warm p95 on this hardware, stated |
| G7 structured validity | yes | needs the live pair for the numerator |
| G8 reliability | reduced | 1/10/25 instead of 1/10/25/50; gateway overhead measured in replay mode, live numbers marked CLI-bound |
| G9 extended | no | P1, out of scope |

If G4 or G5 miss, the FAIL is published with the actual number. That is the designed outcome, not
a failure of the project.

## 6. Parallelism: three worktrees

The maintainer builds U0 on `main` and freezes the contracts. Then three Sonnet subagents work in
three separate git worktrees on three branches, on disjoint file sets, and the maintainer merges
them into `main` at the end. The full partition, file ownership and exit evidence per track are in
`docs/TRACKS.md`.

- Track A, `slice/a-api-cache`: J01 API surface plus J02 cache and guards.
- Track B, `slice/b-router-cascade`: J03 router plus J04 verified cascade.
- Track C, `slice/c-economics-ops`: J05 economics and telemetry plus J06 reliability and dashboard.

Three agents at once, inside the user's cap of 6 Sonnet, and no subagent spawns its own.

## 7. Deployment (later, not in the 2 days)

The gateway is long-lived and stateful: a SQLite ledger, an in-memory vector index, ONNX sessions
and a warm connection pool. That is a poor fit for a serverless function. Plan: the Next.js
dashboard on Vercel pointing at a configured base URL, and the gateway on a small always-on host.
Nothing in the 2 days depends on this choice.
