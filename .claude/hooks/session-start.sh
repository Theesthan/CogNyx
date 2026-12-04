#!/usr/bin/env bash
SLICE_FILE=".claude/state/slice"
if [ -f "$SLICE_FILE" ]; then SLICE="$(cat "$SLICE_FILE")"; else SLICE="U0 - umbrella (contracts not yet frozen)"; fi
cat <<MSG
[CogNyx project rules; full detail in CLAUDE.md + docs/PRD.md]
- Source of truth: docs/PRD.md. P0 = J01..J06. Respect the Non-Goals (section 3).
- Current slice: ${SLICE}
- Never serve an unverified SLM draft. Reject means discard, then strong, or a typed error.
- Stamp execution_mode=live|replay on every attempt, metric, report and dashboard panel.
- Fail closed: cache doubt = miss; NLI/judge/index timeout = escalate.
- No number is real until measured. self_evaluation.py prints FAIL when a gate misses.
- Every attempt costs, rejected drafts included. Ledger before claims.
- TDD: failing test first (show RED), then implement (show GREEN).
- Ask before changing a threshold, a cost formula, a cache policy or a frozen contract.
MSG
exit 0
