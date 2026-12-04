# Dataset card: the CogNyx held-out evaluation set

Required by PRD section 7. Read this before quoting any quality number.

## What it is

`data/evalset/evalset.jsonl`, 120 items, built by `scripts/build_evalset.py`.

| Field | Value |
|---|---|
| Items | 120 |
| Tasks | 30 QA, 30 code, 30 math/logic, 30 structured JSON |
| Groups | 24 (6 per task) |
| Source | authored in this repository |
| Licence | CC0-1.0, authored for this repository |
| SHA-256 | `ac931bc54519dd87020a737c3e1bf507be19d664932950230415380c8b1463bf` |
| Built | 2026-12-04 |

Every item carries `id`, `task`, `group`, `source`, `license`, `messages`, `check` and
`max_output_tokens`. Integrity is enforced by `backend/tests/test_evalset.py`, which fails the
build on a duplicate prompt, a missing group, a missing provenance field, an unbalanced task
count, or a check kind no checker implements.

## Why it is authored rather than sourced

A borrowed benchmark brings licence terms that restrict publishing model outputs, and most
public sets have unknown contamination against a frontier pair. Authoring the items keeps the
licence clean and lets every answer be machine checkable.

**The cost of that choice, stated plainly: these are authored and templated prompts, not a
sample of a production workload.** A result on this set measures the pair's behaviour on these
24 groups of tasks and nothing wider. It is not evidence about real traffic, and no claim in
this repository may be phrased as if it were.

## Rubric: how an answer is scored

Scores are normalized into [0, 1]. `backend/app_eval/checks.py` holds the implementations.

| Task | Checker | Rule |
|---|---|---|
| math | `numeric` | the last number in the reply, within a declared tolerance. No number is 0.0, not an exclusion |
| QA | `exact_match` | exact match after documented normalization (NFKC, lower, strip, punctuation, whitespace collapse) against the expected answer plus a declared `also_accept` list |
| code | `unit_test` | 3 hidden test cases per item, all must pass |
| json | `json_schema` | schema compliance is necessary but not sufficient: the score is the fraction of `expected_fields` whose values are correct, so schema-valid JSON with wrong values cannot reach 1.0 |

Two deliberate leniencies, because they measure formatting habits rather than correctness: a
fenced code block is stripped before checking, and a reply that shows its working is scored on
its final number.

## The code harness

`check_unit_test` executes model-generated code. It is confined: an isolated interpreter
(`python -I`, which drops the working directory from `sys.path`), an empty temporary working
directory, an emptied environment, and a hard per-item timeout. A hostile or non-terminating
answer scores 0.0 with "timeout" in the detail rather than hanging the run.

This harness exists for benchmark scoring only. It must never be pointed at live user traffic
(PRD section 5, J04).

## Uncertainty and exclusions

- No human annotation, so there is no inter-annotator agreement to report. Every label is a
  deterministic program, which removes annotator noise and also removes any ability to score
  subjective quality. **There is no subjective QA category**, and the PRD's blinded human rubric
  option is unused.
- No item is excluded at scoring time. A failed, errored or timed-out request scores 0.0 and is
  counted in the denominator, per PRD section 6.
- QA items were chosen to have stable, uncontested answers. Questions whose answer is disputed
  or changes over time (longest river, most moons, current office holders) were deliberately
  left out, because a wrong ground truth is worse than a missing item.
- The `math/percent`, `math/word-rate` and `math/word-ratio` groups use a 0.01 tolerance so a
  correctly rounded answer is not marked wrong.

## Splits

This file is the **held-out test set**. It is never used for training, for calibration, or for
fitting a routing threshold.

Router training and calibration use a separate collection under `data/splits/`, produced by
`scripts/collect_pairs.py`, grouped by source, template and near-duplicate family. The `group`
field exists so that grouped splitting is possible and no near-duplicate leaks between train,
calibration and test. Any overlap between `data/splits/` and this file is a bug and must fail
the evaluation, not be worked around.

## Fixtures are not data

`data/fixtures/` holds recorded provider responses for CI and the offline demo. They carry
`execution_mode=replay` and `usage_source=fixture`. They exercise plumbing. They establish
nothing about model quality, latency or cost, and `scripts/self_evaluation.py` is required to
label them as replay and refuse to let them satisfy gates G4 or G5.
