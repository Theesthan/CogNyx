# CogNyx v1.0 — Adaptive LLM Routing, Verified Cascades and Inference Economics

**Product requirements document | 1 December 2026 | Proposed, not implemented**  
**MVP release:** 8 December 2026 · **Extended release target:** 15 December 2026  
**Audience:** Maintainer, coding agents, AI/ML engineers and infrastructure reviewers

## 1. Executive summary

CogNyx is a local-first, OpenAI Chat Completions-compatible subset gateway that reduces model-serving cost subject to explicit quality and latency objectives. It combines context-isolated exact and guarded semantic caching, a calibrated LightGBM router, a verified small-to-strong model cascade, telemetry, and offline evaluation. The gateway records the complete cost of each decision, including discarded drafts and failures. It never streams an unverified draft to a client or substitutes a simulated model for a real provider without labeling the mode.

**Product thesis:** many requests can be served by a cheaper model or an equivalent cached answer, but routing only helps if savings survive fair evaluation, hard constraints, adversarial cache cases and realistic load. RouteLLM and FrugalGPT are prior research; CogNyx differentiates through model-pair-specific empirical calibration, safe caching, quality checks, observability, failure handling and reproducibility rather than claiming to invent routing/cascades.

## 2. Personas and user stories

| User | Job | Success |
|---|---|---|
| AI application developer | Change base URL without rewriting client | Standard SDK smoke tests for supported non-stream and stream fields |
| ML engineer | Understand routing decisions | Calibrated probability, feature explanation, model version and reason codes |
| Platform engineer | Operate inference under load | Bounded queues, deadline handling, cost ledger, traces, health and rollback |
| Evaluator | Verify efficiency claims | Reproduce held-out cost-quality curve and compare against baselines |

## 3. Scope and priorities

P0: required December 8. P1: intended December 15 after P0 validation. P2: future work. No assumed GPU, provider subscription or training budget. Reference model pair to be pinned on day 1: locally runnable Qwen/Llama-class instruction SLM plus a stronger local or provider model. Example model names are choices, not latest-model claims. Model IDs, revisions, provider settings and effective prices belong in the run manifest. Recorded fixtures exercise plumbing; only actual model executions establish model quality/latency. No mandatory cloud API keys for demo.

| ID | Priority | Feature |
|---|---|---|
| J01 | P0 | FastAPI gateway, adapters, deadlines, contract tests, deterministic replay |
| J02 | P0 | Exact cache; guarded semantic cache with isolation and adversarial tests |
| J03 | P0 | 18-feature LightGBM router, honest labels, calibration and baselines |
| J04 | P0 | Buffered verified cascade, hard constraints, conservative judge interface |
| J05 | P0 | Per-request cost ledger, metrics/traces, benchmark and dashboard |
| J06 | P0 | Load/fault tests, authentication, budgets, CI/Docker and docs |
| J07 | P1 | Trained DeBERTa response-quality judge and optional PEFT experiment |
| J08 | P1 | ONNX optimization, vector backend option, empirical Pareto explorer |
| J09 | P1 | HDBSCAN/UMAP cluster analytics and temporal drift detection |
| J10 | P2 | Continuous retraining, distributed production deployment, tool/multimodal caching, token-level speculative decoding |

Non-goals: complete OpenAI API parity; implementing token-level speculative decoding; claiming model factuality from NLI; unrestricted tool execution; reusing personalized/mutable/private outputs across requests; online autonomous threshold changes; production SLA claims without deployment data. This is a verified **model cascade**, distinct from speculative token decoding.

## 4. Architecture and request lifecycle

```mermaid
flowchart TD
  A[SDK request] --> B[Auth, tenant, schema, limits, request ID]
  B --> C[Exact cache and eligibility policy]
  C -->|miss| D[Embedding retrieval and entity/NLI verification]
  D -->|miss or abstain| E[Features and calibrated router]
  E -->|weak eligible| F[Small model buffered draft]
  E -->|direct| H[Strong model]
  F --> G[Hard constraints and calibrated response judge]
  G -->|reject or timeout| H
  G -->|accept| V[Final validation]
  H --> V
  C -->|eligible hit| V
  D -->|eligible hit| V
  V --> Z[SDK response or typed error]
  Z --> L[Cost ledger, traces and bounded analytics queue]
```

Every request has a monotonic deadline, policy version and cost budget. Cache and router failures degrade to direct strong route if budget/availability allow. A rejected SLM draft is discarded; never returned as successful fallback if strong model fails. On no valid response, return explicit error. Auth failures do not call providers. Keep stages sequential for baseline; optional speculative parallel strong request is future experimental work with full cost accounting. Analytics never blocks inference beyond bounded enqueue. Record all attempts and cancellation costs where known.

## 5. Functional requirements

### J01 — API and model adapters

Python 3.12, uv lock, FastAPI, async HTTP client with pooled connections. Define `ProviderAdapter.generate(request, deadline) -> CompletionResult`, `stream(...)`, `health()`, `estimate_cost()`; normalized result holds model/revision, text, finish reason, usage, timings and error. Implement two configured live adapters (Ollama/OpenAI-compatible endpoints or approved provider), plus deterministic replay adapter. Replay keys include canonical request and model revision; missing replay entry returns explicit error. Log `execution_mode=live|replay` everywhere. Fail startup on missing required artifact only in explicitly selected mode; optional services degrade.

Support `POST /v1/chat/completions`, `GET /v1/models`. P0 supports text `messages` (system/user/assistant), model alias, `temperature`, `top_p`, max completion length, `stream`, `stop` where adapter supports it, and strict JSON response format subset. Reject unsupported tools, multimodal content, n>1 or unsupported schema fields with documented 400 rather than ignoring. Explicitly support `stream=false` and SSE for supported `stream=true`: standard `chat.completion` and `chat.completion.chunk` structures, choice indices, finish reasons and usage where known; `[DONE]` after normal stream. Buffer any SLM draft until acceptance; verified output may then be emitted in chunks (not true live generation). For direct strong route, permit real streaming only when no full-response hard validation is required. Otherwise buffer. Do not invent provider token counts. If streaming fails after response headers, emit documented stream error and terminate; never silently splice another model's content. SDK tests check both modes, usage, cancellation, errors and unsupported parameters.

Endpoints:

| Endpoint | Contract |
|---|---|
| POST /v1/chat/completions | OpenAI-compatible supported subset; auth, request ID, final response |
| GET /v1/models | Configured aliases only; no secret provider details |
| GET /api/metrics/summary | Time range, sample count, mode, stage quantiles, cost/quality coverage |
| GET /api/traces/{request_id} | Tenant-scoped timing, route, versions and attempt ledger; no prompt by default |
| GET /api/clusters | P1 cluster projection, window metadata, escalation and labeled quality coverage |
| POST /api/simulate-pareto | P1 replay threshold sweep over versioned evaluation traces; no live policy mutation |
| GET /health/live, /health/ready, /metrics | Health and authorized metrics |

Use standard `x-request-id` and optional compact `x-cognyx-route`/trace ID headers; no large JSON telemetry in headers, no sensitive details. Return typed errors for 400/401/403/413/429/502/503/504. Rate limits per tenant, fixed configured upstream endpoints (no arbitrary URLs). Provider secrets in environment/secret store; logs redact credentials.

### J02 — Exact and NLI-guarded semantic cache

Eligibility is checked before lookup and before write. Default exact cache only for deterministic, explicitly cacheable requests under the same tenant and policy; bypass for user-specific secrets/PII, time-sensitive queries, mutating/tool requests, unsupported modalities, streaming constraints not supported, creative/random sampling, or uncertain classification. Semantic reuse P0 restricted to opt-in stateless single user text under a fixed system prompt and compatible task/schema; all other cases exact-only if safe or bypass. Sensitive data detection is imperfect; tenant opt-in and strict task allowlist are primary protections. Never cache errors, partials or unverified outputs.

Exact key: SHA-256 of canonical serialization including tenant/authorization scope, full ordered messages (roles and contents; preserve meaningful whitespace), system prompt/version, model alias and actual model/policy version, generation parameters, output schema, tool definitions where applicable, locale and freshness epoch. No cross-tenant reuse. Cache TTL configured and invalidated on model/policy/system/schema changes; per-tenant deletion and bounded capacity. Store encrypted or local ephemeral entries with minimal metadata; do not log raw text by default. Enforce filters before nearest-neighbor retrieval and again before serve.

Semantic index: local `all-MiniLM-L6-v2` embeddings initially, pinned model; L2-normalize; cosine search top-k in local Qdrant (or exact in-memory cosine baseline for MVP). Version embedding index and avoid mixing revisions. ONNX quantization is P1 optimization only if correctness/latency measured. HNSW candidate recall compared against brute force on labeled pairs. Approximate hit policy:

1. Candidate must match tenant/scope, system/version, model policy, generation settings, locale, task/schema and TTL.
2. Extract and compare entities that matter: numbers, units, dates, identifiers, code strings, paths, operators and negation/action markers. Reject mismatches or uncertain extraction; semantic caching disabled for high-risk tasks.
3. For **every** approximate candidate above retrieval threshold (initial 0.90), run both directions of DeBERTa NLI or equivalent pinned cross-encoder. Require min(entailment(A,B), entailment(B,A)) >= calibrated threshold (initial 0.85) and contradiction below validated ceiling. No bypass at very high cosine. NLI is necessary but insufficient: conservatively reject ambiguity, out-of-domain or missing guard.
4. Validate cached output against current schema/policy and return; otherwise miss. Record candidate score, rejection reason, latency, cache provenance. Fail closed on NLI/model/index timeout; fallback to inference.

P0 test suite >=100 adversarial negative pairs plus >=50 legitimate paraphrase pairs (disjoint held-out groups), including negation, antonyms, numeric/unit swaps, same-name different entity, changed system prompt, tool/schema mismatch, temporal query, PII/tenant isolation, Unicode and whitespace. Report false-hit numerator/denominator among eligible negatives, valid hit recall and cache hit rate. Zero observed false hits is not proof of zero risk. Separate cold/unique workload from warm/repeated and mixed realistic traces; do not artificially inflate savings by duplicating test prompts. Cache disabled by kill switch and deletion policy.

### J03 — Complexity router and data pipeline

`router/features.py` defines 18 deterministic scalar features on the supported text context: (1) token count; (2) character count; (3) unique token ratio; (4) character entropy; (5) message count; (6) max message tokens; (7) fenced code block count; (8) code token fraction; (9) bracket nesting max; (10) indentation depth max; (11) JSON/schema marker count; (12) number count; (13) math operator density; (14) question count; (15) imperative verb count via fixed lexicon; (16) reasoning constraint keyword count; (17) step/list marker count; (18) domain-vocabulary TF-IDF aggregate fit on train only. Specify regex, tokenizer and normalization version, missing/empty behavior, bounded input and tests. No provider output or answer-derived feature leaks into pre-route model.

Label `y=1` if actual small-model output meets task correctness rubric and is within predefined tolerance of the strong-model answer; otherwise 0. Both models evaluated independently on same prompts/config, no assumption strong always correct. Use held-out task answers/unit tests/schema checks, or blinded human rubric for subjective QA. Store prompt group/hash, source/license, task, models/revisions, outputs, usage, latency, label, evaluator and uncertainty. Exclude uncertain labels or report separately. Arena/RouteLLM preference data can bootstrap experiments but not substitute for measured labels on deployed pair. Original RouteLLM pretrained pairs differ; train/calibrate on selected pair. Synthetic fixture labels are for tests only.

Target >=500 paired training/calibration examples (separate from >=200 held-out examples), ideally more; if budget/time insufficient use smaller explicitly labeled pilot with conservative rules, not a fabricated ML result. Group split by source/template/near-duplicate family before training; train/calibration/test disjoint, stratify tasks, optional later time window for OOD. Train constant/base-rate, token-count heuristic, logistic regression and LightGBM; evaluate PR-AUC, AUROC, Brier, ECE, confusion, risk-coverage and per-task performance. Use grouped CV or explicit held-out calibration; Platt scaling default, isotonic only with enough samples. Record seed, environment, feature schema, dataset and artifact hashes. SHAP/permutation or gain explanation clearly labeled (gain is global not per-request). No unsafe serialized artifact loads.

Routing policy: if OOD, unsupported task, missing model, deadline too short for two attempts, hard safety policy, or p(SLM success)<tau_route -> strong directly; else attempt SLM. Fit threshold on calibration set to minimize empirical cost subject to quality floor and latency constraint. Never tune held-out test. Support fixed route and learned route modes; route explanations include p, threshold, policy/model revision and reason, not invented explanations. Validate thresholds by workload/task; fixed defaults are starting points, not calibrated claims.

### J04 — Verified cascade and judge

SLM generates bounded draft. Deterministic validators check JSON parsing and JSON Schema (not merely syntactic JSON), required fields/types, exact formatting/length constraints and Python syntax when explicitly requested. AST parsing is syntax evidence, not semantic correctness; benchmark code tests execute only in an authorized isolated test harness, never arbitrary live-user generated code on host. Reject unsupported constraints rather than silently claiming validation. On hard failure -> strong if available and budget allows.

P0 judge interface supports calibrated model if genuinely trained, otherwise deterministic task validators plus conservative abstention or an explicitly configured evaluator. Replay judge scores are labeled fixtures. Unverifiable tasks go strong by default; do not present untrained NLI as correctness judge. P1 train DeBERTa sequence classification (prompt + draft + task rubric representation) on independent actual outputs with correctness/adherence labels; full classifier fine-tuning baseline, optional LoRA/QLoRA if hardware and licensing fit. Split by prompt group; avoid judge-training and evaluation overlap. Evaluate AUROC/PR-AUC, false acceptance of incorrect drafts, risk-coverage, Brier/ECE, truncation, task slice, bias and p95 inference time. Calibrate on separate data; no fixed 0.78 probability claim. If judge is uncertain/timeout/unsupported, escalate. For generated code/maths, prefer task-specific validators where available. Judge is not an oracle of factual truth.

Hard validators run again on final output; on strong failure return typed validation error, not noncompliant success. No more than one SLM and one strong attempt by default plus bounded transport retries when safe, respecting deadline/budget. Track accepted draft, rejected draft, direct strong, escalated strong, cache hit, errors and cancellations. Record draft token costs even when rejected. Guard against prompt injection into judge via data-only prompt handling and adversarial test set. Never expose hidden provider reasoning or secrets.

### J05 — Cost, latency and observability

Use monotonic stage timers; per attempt fields `request_id`, `tenant_scope`, `mode`, `model_id`, `provider`, `input_tokens`, `output_tokens`, `usage_source`, `price_table_version`, `actual_or_estimated`, `cost_usd`, `started/finished`, `status`. If provider usage missing, estimate from pinned tokenizer with flag; unknown costs not silently zero. Pricing table effective date and input/output/cached-token pricing; account for rejected drafts, retries, cache embedding/NLI/judge, storage and local compute. For local models, report hardware-time cost under documented amortization/energy assumptions separately from API spend. Show both provider-spend savings and fully modeled cost; no “$0 inference” except zero external spend where accurate. Keep billing estimates distinct from actual invoice data.

Define C_total = sum all attempt costs + allocated cache/router/judge/index compute. Cost reduction = 1 - sum(C_cognyx)/sum(C_strong_baseline) on identical requests and pricing assumptions. Quality retention = Q_cognyx / Q_strong (nonzero baseline); absolute accuracy loss = Q_strong - Q_cognyx in percentage points. Failed/timed-out requests count as failures in quality and include incurred cost. Report quality by task, model and cache status. Online quality only from labeled feedback or explicitly designated proxy, not all judge scores.

Metrics: request/attempt counts, accepted and escalated rates, cache hit/false-hit audit rates, errors, concurrency/queue depth, token usage, provider and local cost, stage p50/p95/p99, TTFT (time to first emitted token), completion latency, throughput, judge and router overhead. Stage timings do not sum to end-to-end when overlapped; include queue and serialization. Use OpenTelemetry traces (span per stage/attempt) and Prometheus-compatible low-cardinality metrics; request IDs in traces, never metric labels. Pin GenAI semantic convention version. Bounded asynchronous telemetry queue, report dropped records, durable append-only SQLite/Postgres ledger for prototype; avoid blocking provider calls on analytics. Per-tenant retention and deletion; no raw prompts in logs by default.

Dashboard: live cascade inspector (real measured durations, replay watermark), summary with denominators, actual mode and cost source, route distributions, uncertainty and failure reasons. P1 Pareto slider replays recorded per-request predictions, outcomes and actual available costs over a threshold grid; disclose incomplete counterfactuals and never imply it changes production policy. P1 2D cluster explorer labels outliers and time window. Accessible loading/error/empty states; no misleading gauges when samples are absent.

### J06 — Reliability, security and deployment

- Local loopback default; shared deployment requires authentication with scoped API keys, tenant isolation, rate/token quotas and maximum body/context/output sizes. Secret management, redaction, explicit upstream allowlist, TLS at deployment boundary, no arbitrary network destinations. Cache poisoning mitigated by admission policy and output validation. Threat-model prompt injection, cross-tenant leakage, resource exhaustion and malicious model responses.
- Async worker/concurrency semaphore per provider; bounded queue and admission control; 429 with retry guidance when saturated. Request deadline propagated through all stages, cancel upstream work on disconnect where supported. Bounded exponential retry with jitter only before response emission, respect provider rate limits, idempotency/attempt IDs; record duplicate cost risk. Circuit breaker for failing provider, health checks, stale/unavailable states. Never route to weaker unverified model on strong outage. Cache failure = safe miss, router/judge failure = direct strong or explicit error. Fault tests cover timeout, 429, 5xx, malformed provider JSON, worker/index failure and canceled stream.
- Budget caps enforced using conservative token cost reservations; reject or use allowed safe route when insufficient, record estimate vs actual. Atomic ledger updates and unique request/attempt IDs. No automatic unbounded provider retries. Load shedding and queue metrics.
- Docker Compose gateway + optional local vector store/telemetry/dashboard, non-root images, locked dependencies, CI lint/type/unit/integration/SDK/security/benchmark smoke. `make demo`, `make test`, `make eval`, `make load` or equivalent documented scripts. Artifact prefetch separate from runtime. Health/startup does not depend on cloud in replay mode. Model registry via versioned manifest (MLflow optional, not mandatory); staged config/artifact rollout and rollback to previous router or strong-only, cache invalidation on policy change. Runbook for outage, drift, budget and data deletion.

### J07–J09 — Extended ML and optimization

J07 judge training pipeline as above; compare hard-only, learned judge and stronger evaluator on held-out data. Report false acceptance and avoid leaking the evaluator's labels into test. Model card and training compute. J08 ONNX benchmark baseline vs quantized encoder/judge on same hardware and pairs, measure memory, warm/cold p95 and decision disagreement; enable only if validated. J09 cluster high-dimensional normalized embeddings with HDBSCAN (or documented reduction preserving neighborhoods); UMAP primarily for 2D visualization with fixed seed. Fit on bounded opt-in/redacted telemetry window, publish cluster version, noise rate and assignment method for new samples; never infer human identity. Compare reference/current windows using embedding distance/distribution shift (e.g. MMD with permutation or a simple documented drift statistic), outlier share, route distribution and labeled failure rate with minimum sample counts. Require persistent threshold crossing across two windows; alert with evidence and sample sizes, not automatic retraining. Validate against injected distribution shift plus stable control; report detection delay and false alarms. Refit/recalibrate offline and evaluate before promotion.

## 6. Evaluation protocol, baselines and quantitative gates

Freeze held-out >=200 prompts, 50 each QA, code, math/logic, structured JSON; source licenses, grouped splits, expected answers/tests and rubric. Prefer exact match/F1 with documented normalization, hidden unit tests in isolated harness, numeric tolerance, schema plus field correctness; subjective QA blinded human rubric or independently validated evaluator. Normalize task quality into [0,1], report macro/micro scores, failure count, per-category outcomes and paired bootstrap 95% CIs. Judge used for routing must not be sole benchmark ground truth. Compare identical prompts, output length limits, model revisions and temperature, use independent cache stress set, repeated seeds if sampling. Record baseline always-strong and always-small live executions plus all attempts needed for offline policy replay; missing counterfactuals marked, not imputed as measured. Offline replay estimates cost and quality for routing choices; actual online latency/throughput only from end-to-end runs. Report fixtures and live separately.

Baselines/ablations: strong-only, small-only, random at matched strong-call fraction, token-length heuristic, logistic router, LightGBM router, always-small+hard validator, + learned judge, + exact cache, + semantic cache without NLI (offline adversarial comparison only), + NLI/entity guards. Report cost, quality, latency, escalation and cache false hits; ablate features and calibration; plot empirical Pareto frontier (cost versus quality, latency annotated). Compare with RouteLLM-style baseline only if pair retrained or mismatch documented. Include risk-coverage diagram, threshold selection, five failure examples and limitations. Never publish illustrative results as measured.

| Gate | P0/P1 requirement |
|---|---|
| G1 SDK | All supported request/response/stream/cancellation contract fixtures pass; unsupported parameters explicitly rejected |
| G2 security | Zero cross-tenant hits, unverified draft leaks and forbidden cache reuse on adversarial tests; all fault/scope/limit tests pass |
| G3 cache | 0 observed false hits on >=100 held-out negative pairs; valid paraphrase recall reported (target >=70%); record CIs/denominators |
| G4 quality | Target >=98% relative quality retention AND <=2 percentage point absolute loss vs strong-only on paired held-out set; report CIs |
| G5 economics | Target >=60% modeled cost reduction with full ledger on representative workload; also report provider spend and cold/unique-only results |
| G6 router | Feature+classifier p95 <=15 ms warm target on reference hardware, excluding embedding/NLI/provider; report calibration and comparison to heuristic |
| G7 validation | 100% successful structured responses schema-compliant; count failures as quality failures; target >=95% valid successful response rate on held-out structured tasks |
| G8 reliability | Load/fault tests at concurrency 1/10/25/50; no isolation leaks or unbounded queues, clean errors/cancellation; publish actual latency/throughput |
| G9 extended | P1 judge lowers false accept at viable cost; drift stable-vs-shift experiment; Pareto data provenance; ONNX accuracy/latency comparison |

Cost and quality goals are experimental hypotheses, not hard-coded PASS outputs. G4/G5 release claims require live or clearly labeled replay of actual model outcomes with uncertainty; fixture-only pass does not establish effectiveness. If missed, publish FAIL and actual results, retain conservative baseline and mark optimization experimental. End-to-end p95 latency reduction >=45% is stretch, not a guaranteed property; full SLM generation may take seconds. Warm semantic lookup target <=8 ms and judge <=25 ms only stretch profiling goals, not universal SLOs. No “sub-50 ms cascade” claim; distinguish decision overhead, TTFT and full generation.

Performance methodology: document CPU/GPU/RAM/OS, model sizes and quantization, batch size, worker count, request mix, cache warmth, provider/network, token lengths and seeds. Run separate cold/warm trials; at least 200 requests per tested load point where budget allows, report sample count, error rate, p50/p95/p99, RPS and peak memory. p99 with small n is descriptive only. Add 100 concurrent clients as stress characterization if resources permit, not an assumed production capacity. Replay load measures gateway overhead; live load measures entire system, limited by provider quotas. Report saturation and queue shedding honestly.

## 7. Data/model lifecycle and file layout

```text
backend/app/
  main.py  config.py  schemas.py  auth.py  policies.py
  providers/{base,ollama,openai_compatible,replay}.py
  cache/{exact,semantic,guard,keys}.py
  router/{features,classifier,calibration}.py
  cascade/{engine,validators,judge}.py
  analytics/{ledger,metrics,clusters,drift}.py
backend/tests/{test_sdk,test_cache_isolation,test_router,test_cascade,test_faults}.py
scripts/{collect_pairs,train_router,train_judge,benchmark_router,load_test,self_evaluation}.py
data/{manifests,fixtures,splits}/
artifacts/{router,judge,embedding}/       # hashes; large weights external with pinned revisions
reports/{manifest,metrics,ablation,pareto,failure_analysis}.json|csv|md
frontend/src/                            # inspector, metrics, threshold/cluster views
.github/workflows/ci.yml / compose.yaml / docs/adr/ / docs/runbook.md
```

Dataset card: sources/rights, task distribution, split hashes, rubric, annotation uncertainty, exclusions. Model card: training config, feature schema, calibration, limitations, hardware and license. No personal prompts in public dataset; no raw provider keys; only publish outputs allowed by source/provider terms. Versioned artifacts/config with checksum and rollback. CI smoke uses deterministic fixtures, not paid provider calls; live benchmark explicit opt-in. `self_evaluation.py` emits JSON/CSV and nonzero for hard contract/security regressions; empirical target failures visible and cannot be called passed.

## 8. Eight-day sprint and extended milestones

| Date | CogNyx deliverable | Exit evidence |
|---|---|---|
| Dec 1 | Scaffold, pin pair, API/replay adapters, collect labeled data early | SDK smoke and dataset manifest |
| Dec 2 | Live adapters, exact cache, feature extractor | Two real model completions and 18 feature tests, or declared provider blocker |
| Dec 3 | Baselines, LightGBM and calibration | Held-out groups frozen, model/heuristic comparison |
| Dec 4 | Embedding index and all-hit NLI/entity guard | Adversarial cache suite |
| Dec 5 | Buffered cascade and hard validators | Accept/escalate/timeout traces |
| Dec 6 | Ledger, telemetry and actual-pair evaluation | Cost/quality results, ablation |
| Dec 7 | Dashboard, load/fault tests, CI and Docker | Measured stage timings, clean failure handling |
| Dec 8 | Tag, README, demo, limitations | P0 contract/safety gates pass; empirical misses clearly labeled |
| Dec 9–11 | Train/calibrate judge if data/hardware sufficient | Risk-coverage and false-accept analysis |
| Dec 12–13 | ONNX comparisons and Pareto explorer | Measured optimization and valid replay curves |
| Dec 14–15 | Clusters/drift, expanded benchmarks, polish | Drift control/shift experiment and final report |

If two parallel projects exceed available hours, drop dashboard extras, neural judge fine-tuning and clustering before dropping evaluation, cache isolation, or deadlines. Run data collection early within explicit budget; use local/replay mode if no API access. P0 release can use conservative routing and deterministic verification with a clearly marked experimental model; do not claim learned-judge success until evaluated.

## 9. Definition of done and hiring artifacts

MVP: SDK contract works, live adapters or transparently labeled unavailable/replay modes, cache policy tested, calibrated router if sufficient data, buffered verified cascade, complete cost ledger, metrics, reproducible held-out comparison, load/fault/security tests and docs. P1 is done per individually validated component. Produce a 90-second demonstration of hit/miss, small-model acceptance, escalation and safe cache rejection; published actual ablation table, calibration/reliability plots, cost-quality Pareto plot, latency waterfall, deployment instructions and ADRs. Explain route vs judge probabilities, calibration leakage, semantic collision, full economics of rejected drafts, queue/backpressure, streaming trade-offs, model-pair mismatch, and why quality estimates are not truth.

Resume template (only fill measured values): “Built an OpenAI-compatible inference gateway with calibrated LightGBM routing, tenant-isolated NLI-guarded caching and verified model cascading; evaluated [N] held-out prompts and measured [cost reduction], [quality retention], [p95 routing overhead] on [hardware/model pair].” State modeled vs actual spend and fixture vs live results. Document your own contributions and AI assistance.

## 10. References and unresolved decisions

- RouteLLM: https://arxiv.org/abs/2406.18665 and https://github.com/lm-sys/RouteLLM
- FrugalGPT: https://arxiv.org/abs/2305.05176
- OpenAI Chat Completions stream contract: https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events
- NLI candidate: https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall
- MiniLM: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- GenAI telemetry: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md

Unresolved decisions: machine/GPU and memory, exact small/strong model pair and endpoint, training/API spend cap, license/usage terms, available dataset and annotation effort, acceptable quality floor by task and deployment tenancy. Choices in this document are proposed defaults; confirm at kickoff. No CogNyx benchmark has been executed for this PRD and all quantitative targets are hypotheses.
