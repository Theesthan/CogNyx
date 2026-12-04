# Merge checklist: tracks A, B, C into main

Order is A, then B, then C (docs/TRACKS.md). Full suite after each merge, not only at the end.
`git merge-tree` reports all three as textually clean against main, which is necessary and not
sufficient: the items below are the things a clean textual merge gets wrong.

## 1. Regenerate the lock file, do not trust the merge

Line counts before merging: main 1061, A 1353, B 1481, C 1101. Three divergent generated files
merging without conflict markers does not make the result consistent with the merged
`pyproject.toml`. After the last merge:

```
cd backend && uv lock && uv sync --extra dev --extra cache && uv run pytest -q
```

Treat a lock diff that `uv lock` then rewrites as expected, not as a mistake.

## 2. Reconcile the dependency declarations

| Track | Added | Note |
|---|---|---|
| A | `onnxruntime>=1.20`, `tokenizers>=0.20`, `numpy>=1.26` in a **`cache` extra** | an extra, so `uv sync --extra dev` alone does NOT install it |
| B | `jsonschema>=4.23`, `numpy>=2.0`, `lightgbm>=4.5`, `scikit-learn>=1.5`, `scipy>=1.13` | main dependencies |
| C | `opentelemetry-sdk>=1.45.3`, `prometheus-client>=0.26.0` | main dependencies |

- **numpy**: A asks `>=1.26`, B asks `>=2.0`. No git conflict because they sit in different
  tables, but the resolved floor is `>=2.0`. Confirm `onnxruntime` imports and the cache tests
  pass under numpy 2.x before accepting it.
- **mypy overrides**: A adds an override for `onnxruntime`, B for `lightgbm`, `sklearn.*`,
  `scipy.*`, `jsonschema.*`. Both are `[[tool.mypy.overrides]]` blocks and must both survive.
- **`cache` extra**: update the `Makefile` `install` target and `.github/workflows/ci.yml` to
  `uv sync --extra dev --extra cache`, or Track A's cache code is untested in CI. Decide
  deliberately whether the ONNX path is a required extra or an optional one, and if optional,
  make the tests skip with a stated reason rather than fail.

## 3. Fix the U0 tenant-scope defect, and verify it

`backend/app/api/chat.py` returned `f"key:{token[:8]}"`, so two keys sharing an 8-character
prefix collapsed into one tenant scope. Measured by Track C: 4 isolation leaks over 1600
requests; 0 with a proper scope. Track A was asked to fix it in the file it owns.

After merging A, confirm the fix is present and that its regression test exists. Then re-run
Track C's load harness and require **0 isolation leaks**. G8 currently reports a measured FAIL
purely because of this defect, so G8 must be re-measured after the fix and the new number
published either way.

## 4. Wire what Track C deliberately left unwired

Track C did not edit `chat.py` or the frozen `main.py`. Steps are in `docs/runbook.md` section 6:

- adopt `auth.py` scopes in `chat.py` and delete the TODO fallback in `api/admin.py`
- apply the `policies.py` size, quota and budget checks
- wrap the provider in `reliability.GuardedProvider`
- map provider errors through `to_gateway_error`, otherwise saturation surfaces as 502 and never
  as the 429 with retry guidance that J06 requires
- mount the static dashboard

`main.py` is frozen only against the tracks, not against the maintainer. Unfreeze it here,
deliberately, and record that in the commit message.

## 5. Reconcile the gate evidence file schemas

Track C's `self_evaluation.py` reads `reports/cache_eval.json`, `reports/router_latency.json`
and `reports/structured_eval.json`, and it says plainly that it guessed their shapes. Compare
against what Tracks A and B actually write and fix the reader, not the writers, unless the
writers are wrong. Until they line up, G1, G2, G3, G6 and G7 read NO DATA, which is correct
behaviour and not a passing grade.

## 6. Then, and only then

- `make gates` green on merged main
- `/verify-gates` via the `gate-verifier` agent, publishing every FAIL and NO DATA
- `staff-engineer-review` on the combined diff
- README numbers filled in only from `reports/`, with denominators, n, mode and intervals
