# Rule: every attempt costs

Always on. Applies to `analytics/ledger.py`, `providers/`, `cascade/` and every savings claim.

- One ledger row per attempt, with `request_id`, `tenant_scope`, `mode`, `model_id`, `provider`,
  `input_tokens`, `output_tokens`, `usage_source`, `price_table_version`,
  `actual_or_estimated`, `cost_usd`, `started`, `finished`, `status`.
- Rejected drafts, retries, cancellations and failures all get rows. A discarded draft that cost
  tokens is still spend.
- Cache, embedding, NLI, router and judge compute are allocated into `C_total`, not dropped.
- Provider usage missing means estimate from the pinned tokenizer and set the flag. An unknown
  cost is never silently zero.
- Local model time is reported as hardware time under documented amortization and energy
  assumptions, **separately** from API spend. "$0 inference" is only ever a statement about
  external spend, and only when accurate.
- Provider spend and fully modeled cost are two separate columns in every report. Billing
  estimates stay distinct from invoice data.
- `C_total` and the cost reduction formula follow PRD section 5 (J05) exactly, over identical
  requests and identical pricing assumptions. Failed and timed-out requests count as quality
  failures and their incurred cost still counts.
- Budget caps use conservative reservations before the call, and the ledger records estimate
  versus actual. Ledger writes are atomic with unique request and attempt IDs.
- Do not quote a savings percentage until `/cost-audit` passes.
