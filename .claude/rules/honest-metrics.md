# Rule: no number is real until it was measured

Always on. Applies to `scripts/`, `reports/`, `frontend/`, README and every claim in any doc.

- Gates G1 to G9 (PRD section 6) are **hypotheses**. Never hard-code a PASS. `self_evaluation.py`
  prints the measured value, prints FAIL when a target is missed, and exits non-zero on contract
  or security regressions.
- `execution_mode=live|replay` is stamped on every attempt, ledger row, metric, trace, report row
  and dashboard panel. A fixture result is never presented as a model result. Fixture runs
  exercise plumbing only; they cannot establish quality, latency or savings.
- Every rate ships its numerator, denominator, sample count and a 95% confidence interval.
  A p99 on a small n is descriptive only, and must be labeled as such.
- Missing counterfactuals are marked missing, never imputed as measured.
- Illustrative or target values never appear in a results table, the README or the resume
  template. Fill the resume template only with values this build actually measured.
- "Zero observed false hits" is reported with its denominator and the sentence that it is not
  proof of zero risk.
- No dashboard gauge renders a value when the sample set is empty: show an explicit empty state.
- If a gate is missed, publish the FAIL and the actual result, keep the conservative baseline and
  mark the optimization experimental. A published FAIL is a success for this project.
