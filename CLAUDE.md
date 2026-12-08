# CLAUDE.md - CogNyx (Adaptive LLM Routing, Verified Cascades, Inference Economics)

> **CogNyx**: an OpenAI-compatible gateway that serves the cheapest model that provably passes,
> and prices every decision honestly (rejected drafts included).
> This file is your always-on memory. Read it, then `docs/PRD.md` in full, before doing anything.
> **New session?** Run `/kickoff`. Current slice: `.claude/state/slice`.

---

## 0. Prime directives (do not violate)

1. **The PRD is law.** `docs/PRD.md` is the single source of truth. Build only what it scopes.
   P0 (J01 to J06) before P1 (J07 to J09). Respect the Non-Goals in PRD section 3.
2. **Never return an unverified draft.** A small-model (SLM) draft is buffered until validators
   plus judge accept it. A rejected draft is discarded, never served as a fallback when the
   strong model then fails. No valid response means an explicit typed error, not a guess.
3. **Never pass a simulation off as a provider.** `execution_mode=live|replay` is stamped on
   every attempt, ledger row, metric, trace, report and dashboard panel. A missing replay entry
   is an explicit error, never a synthesized answer.
4. **Fail closed, everywhere.** Cache miss on any doubt. NLI/index/judge timeout means
   escalate to inference. Router or judge failure means direct strong route or typed error.
   Provider outage never demotes a request to an unverified weaker model.
5. **No number in this repo is real until it was measured.** The gates G1 to G9 (PRD section 6)
   are hypotheses, not expected outputs. `scripts/self_evaluation.py` prints the measured value
   and FAIL when missed, and exits non-zero on contract or security regressions. Never hard-code
   a PASS, never present an illustrative figure as a result, never fill the resume template or
   README with an unmeasured number.
6. **Every attempt costs.** The ledger records rejected drafts, retries, cancellations, embedding,
   NLI and judge compute. Provider spend and fully modeled cost are reported as two separate
   columns. "$0 inference" is only ever about external spend.
7. **Tenancy is a hard wall.** Cache keys include tenant and authorization scope. Zero
   cross-tenant reuse, ever. Eligibility is checked before lookup AND again before write/serve.
8. **Deterministic core under the ML.** Hard validators (JSON Schema, required fields, length,
   syntax) are the floor and run again on the final output. The learned judge and the learned
   router sit on top: they may escalate, re-rank or explain, never bless output the deterministic
   layer rejected.
9. **Slice discipline.** After each slice: run its exit evidence, update `.claude/state/slice`,
   commit, stop for review. Ask before changing a threshold, a cost formula or a cache policy.

## 1. What this folder is

Project root (`CogNyx`), git remote `https://github.com/Theesthan/CogNyx.git` (account: Theesthan).
Layout (PRD section 7):

```
.
|- CLAUDE.md . README.md . compose.yaml . Makefile . pyproject.toml . uv.lock
|- .claude/   settings . hooks . commands . agents . rules . state
|- docs/      PRD.md . runbook.md . adr/ . DATA_NOTES.md
|- backend/app/   main.py config.py schemas.py auth.py policies.py
|                 providers/{base,ollama,openai_compatible,replay}.py
|                 cache/{exact,semantic,guard,keys}.py
|                 router/{features,classifier,calibration}.py
|                 cascade/{engine,validators,judge}.py
|                 analytics/{ledger,metrics,clusters,drift}.py
|- backend/tests/ test_sdk . test_cache_isolation . test_router . test_cascade . test_faults
|- scripts/   collect_pairs . train_router . train_judge . benchmark_router . load_test . self_evaluation
|- data/      manifests/ fixtures/ splits/
|- artifacts/ router/ judge/ embedding/      (hashes here; weights external, revisions pinned)
|- reports/   manifest . metrics . ablation . pareto . failure_analysis
|- frontend/  React + Vite + TS: route map, live operator view, measured results view
```

## 2. Build workflow: the umbrella method

One umbrella (a thin end-to-end skeleton plus the shared contracts) goes up first; the feature
slices then hang off it and can be built in parallel without colliding. The contracts are
`backend/app/schemas.py`, `providers/base.py` (`ProviderAdapter`), `analytics/ledger.py` row
shape and the `data/manifests/` run manifest. **Freeze those first.** Changing a contract after
the slices start is the one thing that breaks the method, so a contract change stops all slices
and goes through the user.

| Slice | Owns | Exit evidence |
|---|---|---|
| U0 umbrella | schemas, adapters, ledger row, replay adapter, manifest, `/health`, CI, Docker | SDK smoke green in replay mode, manifest written, contracts frozen |
| J01 API | chat completions subset, SSE, deadlines, typed errors, model aliases | contract fixtures pass, unsupported params rejected with 400 (G1) |
| J02 cache | exact keys, eligibility, embeddings, entity and NLI guard | adversarial suite: 0 false hits on 100+ negatives, recall reported (G2, G3) |
| J03 router | 18 features, labels, LightGBM plus baselines, calibration | held-out groups frozen, PR-AUC/Brier/ECE, p95 feature+predict (G6) |
| J04 cascade | buffered draft, hard validators, judge interface, escalation | accept/escalate/timeout traces, schema compliance (G7) |
| J05 economics | cost ledger, metrics, OTel traces, dashboard | cost and quality table with denominators and CIs (G4, G5) |
| J06 reliability | auth, quotas, budgets, load and fault tests, docs, runbook | concurrency 1/10/25/50 clean, no leaks or unbounded queues (G8) |
| J07 to J09 | trained judge, ONNX, Pareto explorer, clusters and drift | P1 only, each validated on its own (G9) |

**Cut order when behind** (PRD section 8): drop dashboard extras, then the neural judge, then
clustering. Never drop evaluation, cache isolation or deadline handling. A conservative
deterministic cascade with a clearly marked experimental router is a valid P0 release.
`/slice` shows where you are. `/verify-gates` runs `self_evaluation.py` via the `gate-verifier` agent.

## 3. Engineering standards (shared with the global rules)

These come from the user's other repos (billos, accessflo, apod) and hold here too.

- **Think before coding.** State assumptions. If two readings exist, present both. If a simpler
  path exists, say so. If something is unclear, stop and name it.
- **Simplicity first.** Minimum code that solves the problem. No speculative abstraction, no
  interface with one implementation, no config for a value that never changes. 200 lines that
  could be 50 get rewritten.
- **Surgical changes.** Every changed line traces to the request. Do not improve adjacent code.
  Remove only the orphans your own change created.
- **Goal-driven.** "Add X" becomes "add the failing test, then make it pass".
- **TDD is mandatory** (user rule): write or extend the test, run it, show RED, implement, show
  GREEN, refactor. No production code without a test that failed first. UI changes get a
  Playwright check with screenshots.
- **Staff-engineer review** (user rule): before calling any change done or opening a PR, invoke
  the `staff-engineer-review` skill on the diff and show its PASS/WEAK/FAIL table.
- **Files stay small.** 200 to 400 lines typical, 800 hard max. Many small modules over few big
  ones. Functions under 50 lines. No nesting past 4 levels.
- **Immutability.** Return new objects; do not mutate inputs. `router/features.py`,
  `cascade/validators.py` and the cost functions stay pure: no I/O, no model, no network.
- **No em dashes** in any writing: code, comments, docs, commits, PR bodies, UI copy.
- **Security before commit:** no hardcoded secrets, all boundary input validated, no raw prompt
  text in logs by default, credentials redacted, rate limits on every endpoint, upstream
  endpoints from an allowlist (never a URL from a request).
- **The user merges PRs.** Never merge, never enable auto-merge, never force-push a shared branch.
  "Green and mergeable" is the done state.
- Run `ruff check`, `mypy` and `pytest` before declaring anything done.

## 4. Stack (LOCKED: do not add a second library for a job already done)

- **Backend:** Python 3.12, `uv` lock, FastAPI, pydantic v2, httpx (pooled, explicit timeouts),
  LightGBM plus scikit-learn (calibration), sentence-transformers `all-MiniLM-L6-v2` (pinned),
  a pinned cross-encoder NLI model, SQLite for the append-only ledger, OpenTelemetry plus a
  Prometheus-compatible exporter. Vector search: in-memory exact cosine for the MVP; local
  Qdrant only once recall is actually compared against brute force.
- **Frontend:** **React + Vite + TypeScript** in `frontend/` (user decision, 2026-12-08, replacing
  the earlier no-build static page). `npm run build` writes `frontend/dist/`, which FastAPI mounts
  at `/dashboard` and which deploys to Vercel as static files; `VITE_API_BASE` sets the gateway
  URL at build time, never from the page URL. Charts stay hand-rolled SVG (the route map is the
  design's signature, see `DESIGN.md` and `.impeccable/`). Do NOT add a charting library, a state
  manager or a component kit. Tests: Vitest + Testing Library (`npm test`), Playwright in the
  installed Chrome (`npm run e2e`).
- **Models:** the pair is pinned on day 1 and recorded in `data/manifests/`. Local first
  (Ollama, OpenAI-compatible) so the demo needs no cloud key. Replay adapter covers the test suite.
- **Deploy:** Vercel for the frontend later. The gateway is long-lived and stateful (ledger,
  index, local models), so it does not belong in a serverless function: plan a separate host and
  keep the frontend talking to a configured base URL.

## 5. Skills, agents, commands, hooks

**Skills to use** (verified present in this environment):

- `superpowers:brainstorming` before any new slice; `superpowers:systematic-debugging` for
  calibration, cache and streaming bugs.
- `tdd-workflow` plus `python-testing` for every slice; `verification-loop` before "done".
- `staff-engineer-review` on every diff (user rule); `/code-review` plus `/security-review`
  before the tag, including a prompt-injection pass on the judge and the cache guard.
- `api-design` for the chat completions subset; `backend-patterns` for the gateway.
- `frontend-design:frontend-design` plus `dataviz` for the dashboard; `frontend-slides` for the
  final deck.
- `claude-api` whenever an Anthropic model or SDK is in scope (read before answering).
- `e2e-testing` plus Playwright for the dashboard and the 90-second demo capture.

**Agents** (`.claude/agents/`): `gate-verifier` (read-only, measures G1 to G9, never edits).
Plus globals: `code-reviewer`, `security-reviewer`, `tdd-guide`, `python-reviewer`, `e2e-runner`.
Agent cap (user rule): at most 3 Opus, 1 Fable or 6 Sonnet subagents at once, counting nested
ones. Queue beyond that. Tell every subagent not to spawn its own.

**Commands** (`.claude/commands/`): `/kickoff` . `/slice` . `/verify-gates` . `/cost-audit` .
`/cache-adversarial`.

**Rules** (`.claude/rules/`, always honored): `no-unverified-output` . `honest-metrics` .
`tenant-isolation` . `cost-accounting`.

**Hooks** (`.claude/hooks/`, non-blocking): session start prints the slice plus the prime
directives; post-edit runs `ruff` plus `pytest -q` on the backend.

## 6. Repo conventions

- Commits: conventional (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`, `ci:`).
  Commit at every green slice exit. Attribution lines are disabled globally.
- Branches: `slice/<id>-<short-name>` (example `slice/j02-cache-guard`). One PR per slice, keep
  pushing to it; do not open a PR per commit.
- No CI (user decision, 2026-12-08). Local checks are the definition of green: `make lint types
  test` (ruff, mypy, pytest) before every commit. The test suite never calls a paid provider;
  live benchmarks are explicit opt-in.
- `make demo` . `make test` . `make eval` . `make load`. Artifact prefetch is a separate step from
  runtime; startup in replay mode must not need the network.
- Every report lands in `reports/` with its run manifest hash, sample count, mode and CI bounds.

## 7. Definition of done (P0)

SDK contract works in both stream modes . live adapters present or the mode transparently labeled
. cache policy proven by the adversarial suite with zero false hits . router calibrated if the
labels exist, otherwise a conservative documented rule . buffered verified cascade with hard
validators . complete cost ledger . metrics and traces . a reproducible held-out comparison
against strong-only, small-only and heuristic baselines . load, fault and security tests . docs,
ADRs and runbook . a 90-second demo showing a cache hit, a safe cache rejection, an accepted
small-model draft and an escalation.

**Golden rule:** if behind, cut P1 intelligence. Never cut the ledger, the cache isolation tests,
the deadline handling or the honesty of a reported number. A measured FAIL published as FAIL is a
success for this project. A fabricated PASS is the only unrecoverable failure.
