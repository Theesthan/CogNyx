---
description: Measure the build against the P0 release gates G1 to G9.
---
Run `python scripts/self_evaluation.py` and report gates G1 to G9 from `docs/PRD.md` section 6 as a table: gate | measured value | denominator | sample count | mode (live/replay) | target | PASS/FAIL. Prefer delegating to the `gate-verifier` subagent.

Rules: a gate with no data reads NO DATA, never PASS. A fixture-only result is labeled replay and cannot satisfy G4 or G5. Report confidence intervals and denominators for every rate. For each FAIL, name the single smallest change most likely to fix it and cite the PRD section. Never adjust a threshold to make a gate pass; propose it to me instead.
