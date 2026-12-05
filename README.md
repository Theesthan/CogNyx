# CogNyx

An OpenAI-compatible inference gateway that serves the cheapest model which provably passes, and
prices every decision honestly.

Every number below was measured by this build. Three of the nine release gates are published
FAILs. A measured FAIL published as a FAIL is the point of the project; a fabricated PASS would
be the only unrecoverable failure.

## What actually ships

| Layer | State in this build |
|---|---|
| **Exact cache** | Keyed on a SHA-256 over tenant scope plus the full canonical request. On the request path, off by default (`COGNYX_CACHE=exact\|semantic`). |
| **Guarded semantic cache** | Real pinned ONNX MiniLM embeddings, entity checks, and bidirectional NLI entailment on every candidate above the retrieval threshold. No high-cosine bypass. Opt-in per tenant and per task. |
| **Router** | **A fixed small route with a verifiability guard, not a learned one.** No trained router exists: the pilot produced 21 of 22 positive labels, too little variance to fit anything. The 18 features, LightGBM path and calibration are implemented and benchmarked, but the shipped decision is deterministic, and the benchmark that produced G6 ran on synthetic weights. |
| **Verified cascade** | On the request path. A draft is buffered in full, checked by hard validators and the judge, then accepted or escalated. A rejected draft is discarded, never served. A task no validator can check is never drafted at all. |
| **Cost ledger** | Append-only, one row per attempt, rejected drafts included. Two columns, as-metered and modeled, never blended. |

## Measured gates

`make gates` regenerates this table. Source: [reports/self_evaluation.json](reports/self_evaluation.json).

| Gate | Measured | Denominator | Mode | Target | Verdict |
|---|---|---|---|---|---|
| G1 contract | 52/52 tests | tests | replay | all contract fixtures pass | **PASS** |
| G2 isolation | 40/40 tests | tests | replay | 0 cross-tenant hits | **PASS** |
| G3 cache safety | 0 false hits; recall 0.61 | 244 negatives; 92 paraphrases | replay | 0 false hits, recall ≥ 70% | **FAIL** |
| G4 quality | retention 0.998; loss 0.21 pp | 40 paired requests | live | ≥ 98%, loss ≤ 2 pp | **PASS** |
| G5 cost | modeled 8.6% [3.6%, 17.2%] | 40 identical requests | live | ≥ 60% reduction | **FAIL** |
| G6 router latency | p95 46.49 ms | 6000 predictions | replay | p95 ≤ 15 ms | **FAIL** |
| G7 structured | 10/10 compliant | 10 structured tasks | live | 100% compliant | **PASS** |
| G8 reliability | 0 errors, 0 isolation leaks, faults 28/28 | 1600 requests | replay | clean at 1/10/25/50 | **PASS** |
| G9 P1 | NO DATA | - | - | judge, drift, Pareto, ONNX | **NO DATA** |

G9 is P1 and out of scope for this build. NO DATA is reported as NO DATA, never as a pass.

**G4, G5 and G7 above predate the fix for defect 5 below, and are not yet re-measured.** 6 of
40 rows in each chat-mix arm spent more than their output cap and were scored on a spliced final
turn. After the fix, strong-only's 0.900 is at most 0.750, and G5 moves by however many accepted
drafts become escalations.

### Why G5 fails, and why that is a finding rather than a bug

The router refuses to draft a task no validator can check, so 30 of the 40 evaluated items went
straight to the strong model and spent **no draft tokens at all**. The 10 it did draft are the
JSON items, which are also the shortest. The achievable saving is therefore bounded by how much
of a workload is machine-checkable *and* expensive, and on this task mix it is neither. Accepting
unverifiable drafts would raise the number and break the project's first rule.

### What the three arms measured

40 items, live, claude-haiku-5-5 and claude-sonnet-5-5, identical items across arms:

| Arm | micro | code | json | math | qa |
|---|---|---|---|---|---|
| strong-only (baseline) | 0.900 | 1.000 | 0.700 | 1.000 | 0.900 |
| CogNyx cascade | 0.898 | 1.000 | 0.692 | 1.000 | 0.900 |
| small-only | 0.848 | 1.000 | 0.692 | 0.900 | 0.800 |

The cascade keeps 99.8% of baseline quality. It accepted 10 drafts, escalated 0, and routed 30
direct to strong.

## What these numbers are not

- The eval set is **authored in this repository**, 120 items in 24 groups, CC0. It is not a
  sample of any production workload. See [docs/DATA_NOTES.md](docs/DATA_NOTES.md).
- Zero observed false hits is **not proof of zero risk**: it is a count over a finite,
  template-generated set, reported with its denominator.
- Track A disclosed that its word-order guard was designed after seeing held-out failures, so
  that split is no longer blind and the 0/244 needs a fresh confirmation set to stand.
- G6's production-sized benchmark uses **synthetic weights**: it measures the latency of a model
  of that shape, not of a trained router. Three runs on this machine gave 124.4, 61.9 and 46.5 ms.
- Replay load measures **gateway overhead only**. Live latency is dominated by roughly 21 s of
  Claude CLI process start per call and is never published as gateway latency
  ([docs/adr/0001](docs/adr/0001-claude-cli-as-provider.md)).
- The as-metered cost column reads n/a for the comparison because replayed calls were already
  paid for once; billing them again would double count. The modeled column is the comparison.

## Five defects the evaluation found in itself

Each was found by running the harness, and each was fixed with a test that failed first. The
first four were worth 0.20 of apparent model quality: haiku scored 0.648, then 0.773, then 0.848
on the same answers. The fifth ran the other way and inflated scores.

1. JSON fixtures cannot express an int dict key, so a correct `invert_dict` was marked wrong.
2. `exact_match` had no accent folding, so a correctly accented answer scored 0.
3. The Claude CLI exits 1 when a plugin hook fails *after* the model answers; the adapter
   discarded answers already paid for and scored them as model failures.
4. The evidence ledgers are append-only, so re-exporting an arm doubled its rows and inverted G5
   into a 37% cost *increase*.
5. The CLI does not honor `MAX_THINKING_TOKENS=0`: both models think, and thinking counts
   against the item's output cap. When the cap hit mid-answer, the CLI injected a "resume" turn
   and kept only that last turn, which the adapter returned as a complete answer (`315}` for an
   invoice). A continuation that happened to start at the JSON scored as a clean pass, so on the
   arithmetic tool-call set haiku read 0.858 instead of 0.592. An answer that spends more than
   its cap is now `finish_reason=length` with no text, which the cascade already rejects.

## Run it

```bash
uv sync --extra dev --extra cache     # from backend/
make test                             # 791 passed, 1 skipped (an opt-in live call)
make gates                            # regenerates the table above
python -m app.cache.models            # fetch and verify the pinned ONNX weights
```

Replay mode is the default, so a fresh clone and CI never call a paid provider.

```bash
COGNYX_API_KEYS=... COGNYX_ADMIN_API_KEYS=... COGNYX_CACHE=exact \
  uv run uvicorn app.main:app --port 8099
```

The dashboard is at `/dashboard`. It renders an explicit empty state rather than a zero when a
sample set is empty, and stamps `REPLAY MODE` on every panel in replay.

## Read next

- [docs/PRD.md](docs/PRD.md): the specification, and the source of truth.
- [CLAUDE.md](CLAUDE.md): prime directives, the umbrella build plan, stack and conventions.
- [docs/DATA_NOTES.md](docs/DATA_NOTES.md): what the eval set is and is not.
- [docs/adr/0001-claude-cli-as-provider.md](docs/adr/0001-claude-cli-as-provider.md): why the
  provider is the Claude CLI, and what its harness preamble costs.
