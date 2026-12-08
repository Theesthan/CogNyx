# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + Vite with TypeScript, at an Awwwards-level finish (user decision, 2026-12-08). It
replaces the static no-build page. The build is served by the gateway at `/dashboard` and can
deploy as static files with a configured gateway base URL.

## Users

- **Operators** running a CogNyx gateway for their tenant: platform or infra engineers who need to
  know whether the gateway is saving money, where requests went, what is failing, and why one
  request was routed the way it was. They paste a tenant API key; an admin key adds the
  cross-tenant cache diagnosis.
- **Evaluators** who arrive without a key: reviewers, recruiters, a demo audience. They need the
  measured results of the project, FAILs included, without running anything.

## Product Purpose

CogNyx is an OpenAI-compatible gateway that serves the cheapest model which provably passes: an
exact cache, a small-model draft that is buffered and checked by hard validators and a judge,
escalation to a strong model, and a ledger that prices every attempt, rejected drafts included.
The dashboard makes that economy visible and auditable. Success: an operator answers the four
first-screen questions at a glance (is it saving money, where requests went, what is failing,
why one request went there), and an evaluator sees real measured results in under a minute.

## Positioning

Honesty as the mechanism. Every number was measured and ships with its denominator, its
execution mode (live or replay) and, for rates, a 95% confidence interval. Provider spend and
fully modeled cost are two columns that are never blended. A rejected draft still costs. A
published FAIL counts as a result, not an embarrassment.

## Operating Context

The gateway runs locally (Claude CLI provider; replay mode for tests and the demo). Operator
endpoints: `/api/metrics/summary`, `/api/cost/report`, `/api/requests/recent`,
`/api/traces/{request_id}`, `/api/cache/diagnosis` (admin key), `/metrics`. The evaluator view
reads the committed reports in `reports/` at build time.

## Capabilities and Constraints

- `execution_mode` (live or replay) is stamped on every panel; replay values exercise plumbing
  and are never presented as model results.
- An empty sample shows an explicit empty state, never a zero or a drawn gauge. A missing value
  reads `n/a` or `unknown`.
- Rates show numerator, denominator and sample size; a p99 on a small n is labeled descriptive.
- The API key is never read from the page URL; the gateway base URL is a deploy-time setting.
- Data is tenant-scoped; the cache diagnosis spans tenants and needs an admin key.
- No raw prompt text is shown by default.

## Evidence on Hand

- `reports/self_evaluation.json`: the G1 to G9 gate table (chat mix, +2048 thinking allowance).
- README results: four eval sets (chat mix, tool calls, adversarial, arithmetic) under two
  conditions, with per-arm scores, G4 retention and G5 modeled cost reduction.
- `reports/cache_eval.json` (G2, G3), `reports/structured_eval.json` (G7),
  `reports/load_test.json` (G8), `reports/router_latency.json` (G6).
- Absent, never to be fabricated: production traffic, customers, a public deployment, any
  savings figure beyond the measured G5 per workload.

## Product Principles

1. A number appears only with its denominator and its mode.
2. Empty is shown as empty, never as zero.
3. Cost has two columns: provider spend and fully modeled cost.
4. Failures are first-class content, never hidden below the fold.
5. A routing decision is explained per request, step by step, not averaged away.
