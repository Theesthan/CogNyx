---
description: Show the current build slice, its exit evidence, and the next concrete steps.
---
Read `CLAUDE.md` section 2 and `.claude/state/slice`. Tell me the current slice, its exact exit evidence, and the next 1 to 2 concrete steps. Do not build beyond the current slice. If a frozen contract (`schemas.py`, `providers/base.py`, the ledger row shape, the run manifest) would have to change, stop and ask me first. When the exit evidence is met: update `.claude/state/slice`, commit, and stop for review.
