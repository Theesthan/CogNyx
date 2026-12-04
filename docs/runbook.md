# CogNyx runbook

Scope: operating the gateway. Every statement here was checked against the code in this
branch unless it is marked "untested". Numbers are not quoted in this file: measured numbers
live in `reports/` with their sample counts.

## 0. Start, stop, modes

- Replay mode is the default and needs no network. `make demo` (or `docker compose up
  gateway`) starts it on `127.0.0.1:8800`. Replay answers only from recorded fixtures in
  `data/fixtures/`; a request with no recorded entry is a typed `replay_miss` error, never a
  synthesized answer.
- Live mode (`COGNYX_EXECUTION_MODE=live`) uses the Claude Code CLI as the provider (ADR
  0001). The container image does not ship the CLI. Live latency is dominated by CLI process
  boot and must never be quoted as gateway latency.
- No API keys configured means loopback mode: every caller is the local tenant. Set
  `COGNYX_API_KEYS` (comma separated) before exposing the port to anything but this machine,
  and terminate TLS at a proxy.
- `GET /health/ready` states the execution mode. `GET /api/metrics/summary` states the mode,
  the sample count and the denominators of every rate.

## 1. Provider outage

Symptoms: requests return `provider_error` or `provider_unavailable`; the circuit breaker is
open; `/health/ready` reports degraded.

What the gateway does by design:

1. The guarded provider fails fast once the breaker opens (no upstream call, no spend) and
   probes with one request after the recovery window.
2. A request is never answered by a weaker model because the strong one is down. The client
   gets a typed error. A rejected draft is never served as a fallback either.
3. A cache or index failure is a safe miss. A router failure is a direct-strong decision.

Operator steps:

1. Read `GET /api/metrics/summary`: look at `failures.by_last_status` and the attempt
   latency by role. Look at `GET /api/traces/{request_id}` for one failing request.
2. Check the provider outside the gateway (for the CLI: run `claude -p` once by hand).
3. Do NOT switch the strong model to a cheaper one to restore service: that changes what
   "passes" means. If a different model is acceptable, change the pinned pair in the run
   manifest, record why, and expect the cache to be invalidated by the policy change.
4. When the provider returns, the breaker closes after one successful probe. Check that
   the breaker state is `closed` (`GuardedProvider.stats()`; not yet exposed on an endpoint)
   and the error rate recovered before announcing recovery.

Saturation (HTTP 429 with `retry-after`) is not an outage: the bounded queue is full and
load was shed. Raise capacity or lower client concurrency; do not raise the queue bound
without a memory measurement.

## 2. Drift

A drift detector (clusters and temporal drift, J09) is P1 and is not built. What exists:

- Compare `accepted_rate` and `escalated_rate` between two time windows with
  `GET /api/metrics/summary?window_s=...`. A rate has a numerator, denominator and a 95%
  interval: a change inside the interval is not evidence of drift.
- A sustained rise in escalations or in unserved requests means the router or the draft
  model no longer matches the traffic. This is a signal to investigate, not a diagnosis.

Rollback (conservative first):

1. Route everything to the strong model: use the direct-strong router (the U0 default).
2. Disable the semantic cache (Track A's kill switch); exact cache stays tenant-scoped.
3. Re-run `scripts/self_evaluation.py` against held-out data before re-enabling anything.
   A missed gate is published as FAIL and the optimization stays experimental.

## 3. Budget exhaustion

Symptoms: HTTP 429 with code `budget_exhausted`.

- Budgets reserve conservatively before a call (worst case: every input token including the
  CLI harness preamble, plus the full output cap) and settle to the actual cost afterwards.
  An unknown actual cost keeps the reservation as spend: it is never silently zero.
- A tenant with no configured cap is refused, not unlimited.
- The estimate-versus-actual history is in `BudgetGuard.history`.

Operator steps:

1. Confirm the spend in `GET /api/cost/report`: use the **as metered** column for what the
   provider billed (harness included) and the **modeled** column for the per-token view.
   They are never added and never blended. Billing estimates are not invoice data.
2. Raise the tenant cap only on the owner's decision. Do not lower the output cap to make a
   request fit: an over-cap request is rejected, not clamped.

## 4. Data deletion

The ledger is append-only SQLite (`COGNYX_LEDGER_PATH`). It stores attempt metadata (tokens,
costs, timings, status), never prompt text. There is NO deletion endpoint and no automatic
per-tenant retention in this build: deletion is an operator action on the file.

DESTRUCTIVE. Before running anything, check twice:

1. Target: the right file, the right `tenant_scope` (for example `tenant:acme`).
2. Scope: count first, and confirm the count is what you expect.
3. Recovery: copy the ledger file first. A deleted row cannot be reconstructed otherwise.

```text
cp ledger.sqlite ledger.sqlite.bak
sqlite3 ledger.sqlite "SELECT count(*) FROM attempts WHERE tenant_scope = 'tenant:acme';"
sqlite3 ledger.sqlite "DELETE FROM attempts WHERE tenant_scope = 'tenant:acme';"
```

Deleting rows changes every report built from the ledger: note the deletion in the run log.
The cache (Track A) holds its own tenant-scoped entries and has its own purge.

## 5. Observability

- `GET /metrics` (admin scope): Prometheus text. Labels are a closed low-cardinality set;
  request IDs and tenants are never labels. Request IDs appear in traces.
- Stage timings do not sum to end-to-end latency when stages overlap.
- The telemetry queue is bounded. Dropped records are counted in
  `cognyx_telemetry_dropped_total`; a non-zero value means the telemetry is incomplete.
- Logs carry no raw prompt text by default and are credential-redacted.

## 6. Merge wiring (maintainer)

`main.py` is frozen and `chat.py` is Track A's, so Track C ships standalone modules. At merge:

1. `chat.py`: replace the local `authorize()` with `auth.authenticate_request(request,
   "chat")`. The U0 scope `key:<first 8 chars of the token>` makes two keys that share an
   8-character prefix the SAME tenant. `scripts/load_test.py` (default `--auth u0`) detects
   this as an isolation leak; `--auth auth_py` shows the fixed scheme.
2. `chat.py`: call `policies.check_limits`, `RateLimiter.acquire`, and `BudgetGuard.reserve`
   / `settle` around the provider call; wrap cache and router calls with
   `reliability.fail_safe_cache_lookup` / `fail_safe_route`; map `ProviderError` with
   `reliability.to_gateway_error` so saturation is a 429 and an open breaker is a 503.
3. `main.py`: wrap each provider in `reliability.GuardedProvider` (one provider each, no
   fallback), set `app.state.telemetry_metrics`, mount `frontend/` with `StaticFiles` at
   `/dashboard`.
4. Delete the legacy-scope branch in `api/admin.py` (`_visible_scopes`) once `chat.py` stamps
   `principal.tenant_scope`.
5. Run `make test`, `make eval`, `make load`, then `/cost-audit`.

## 7. Untested here

- `Dockerfile` and `compose.yaml`: `docker compose config` validates the compose file, but
  the Docker daemon was not running on the build machine, so no image was built and no
  container was started.
- The dashboard was checked in a desktop browser (empty, populated and error states). The
  phone-width layout was not verified.
