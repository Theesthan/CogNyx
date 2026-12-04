---
description: Audit the cost ledger for completeness and honesty before any savings claim.
---
Read `backend/app/analytics/ledger.py` and the current ledger contents. Verify, and report as a checklist with evidence:
1. Every attempt has a row, including rejected SLM drafts, retries, cancellations and failures.
2. Cache, embedding, NLI, router and judge compute are allocated, not dropped.
3. `usage_source` distinguishes provider-reported from tokenizer-estimated; unknown cost is never silently zero.
4. `price_table_version` and its effective date are recorded; local model time is reported separately from API spend under stated amortization assumptions.
5. `C_total` and the cost reduction formula match PRD section 5 (J05) exactly, on identical requests.
6. Provider spend and fully modeled cost appear as two separate columns.
Then state whether a cost reduction claim is currently defensible. If any row is missing or estimated, say so before quoting any percentage.
