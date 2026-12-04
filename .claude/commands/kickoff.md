---
description: Kick off or resume the CogNyx build. Load the spec, absorb the prime directives, plan the current slice, wait for approval.
---
Read `CLAUDE.md` and `docs/PRD.md` in full, then `.claude/state/slice`. Do NOT write code yet.

Absorb the three rules that shape every design choice:
1. Nothing unverified reaches a client. SLM drafts are buffered until hard validators plus the judge accept them; a rejected draft is discarded, never served as a fallback.
2. Nothing simulated is labeled live. `execution_mode` is stamped on every attempt, ledger row, metric and panel.
3. No number is real until measured. The gates G1 to G9 are hypotheses; `self_evaluation.py` prints the measured value and FAIL when missed.

Then give me, without coding:
(1) a one-paragraph restatement of the goal plus the P0 gates that must pass (PRD section 6),
(2) the plan for the current slice: the exact files you will create or touch, and the failing test you will write first,
(3) anything in the PRD's unresolved decisions (section 10) that blocks this slice and needs my answer now.

Use `superpowers:brainstorming` for a new slice and `api-design` for anything touching the chat completions contract. Wait for my "go", then build the slice, TDD-first, committing at its green exit evidence.
