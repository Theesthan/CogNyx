# ADR 0001: the Claude Code CLI is the model provider

Status: accepted (2026-12-04). Decided by the maintainer.

## Context

The PRD (section 3) requires a pinned small/strong model pair and prefers a zero-key demo. The
build machine cannot host one: 4.1 GB free disk, 2 GB VRAM, no Ollama. A 7B Q4 weight file alone
is ~4.5 GB. The maintainer chose the local Claude Code CLI as the provider, using their own
subscription, so the demo needs no API key and no disk.

## Measured behaviour (2026-12-04, this machine)

Recipe: empty working directory, `-p`, `--model`, `--system-prompt`, `--tools ""`,
`--strict-mcp-config`, `--settings '{"hooks":{}}'`, `MAX_THINKING_TOKENS=0`,
`--output-format json`, stdout redirected to a file.

| Observation | Value | Note |
|---|---|---|
| Correctness | answers correct | `claude-haiku-5-5` and `claude-sonnet-5-5` both usable |
| Preamble per call | 16,253 / 16,275 / 19,579 / 19,636 / 24,516 / 27,199 input tokens | varies with system prompt and run; the two lowest are from the pilot |
| `cache_read_input_tokens` | **0 on every call** | including two calls with the same prefix inside the 1h window |
| List cost, haiku | ~$0.0039 per trivial call | dominated by the preamble |
| List cost, sonnet | ~$0.098 per trivial call | dominated by the preamble |
| API time | 1.5 to 1.9 s | the model is fast |
| Wall clock | 21 s (hooks off), 29 to 35 s (hooks on) | CLI boot dominates |
| Thinking control | `MAX_THINKING_TOKENS=0` works | without it haiku spent 54 of 57 output tokens thinking |
| stdout | JSON only when redirected | stderr carries plugin hook noise; do not parse a merged stream |

The preamble size drifts between otherwise identical invocations, so the prefix is not byte-stable
and the 1h ephemeral cache can never be reused across processes. This is measured, not inferred.

## Decision

1. The pair is `claude-haiku-5-5` (small) and `claude-sonnet-5-5` (strong), pinned in the run
   manifest. Opus is rejected as the strong model on cost: 25x haiku per call here.
2. `providers/claude_cli.py` implements `ProviderAdapter` over a subprocess, with a disk cache
   keyed by a content hash of (model, system prompt, messages, generation parameters) so a rerun
   costs nothing. The replay adapter remains the CI and offline-demo path.
3. The ledger records `harness_overhead_tokens` as its own field. Every cost report carries two
   columns, as PRD section 5 already requires: **as metered** through the CLI harness, and
   **modeled** on published per-token prices with the harness preamble excluded. Neither is
   presented as the other.
4. Label collection and held-out quality evaluation run through this adapter, parallelised across
   workers, because 21 s per call is acceptable offline and the outputs are genuinely real.
5. End-to-end latency figures from live mode are labeled harness-dominated and are not published
   as gateway latency. Gateway overhead is measured in replay mode, which PRD section 6 already
   designates for exactly this purpose.

## Consequences

- **G4 (quality retention) is honest**: the outputs are real model outputs from a real pair.
- **G5 (cost reduction) needs the two-column split.** Relative savings hold (haiku is ~25x
  cheaper than sonnet per call here) but absolute per-request cost is inflated roughly 50 to 100x
  against a real per-token API, because of a fixed preamble unrelated to the request. Any single
  cost-reduction number without the split would be a false claim.
- **End-to-end latency and TTFT cannot be claimed** in live mode. G8 publishes replay-mode
  gateway numbers plus live numbers clearly marked as CLI-bound.
- **G6 is unaffected**: it excludes provider time by definition.
- **The deadline must be enforced around the subprocess, not merely checked before it.**
  U0 shipped it checked-only, and a 40-item pilot stalled: two calls landed, then the
  run sat for 40 minutes with no child process alive and no further progress. The
  adapter now wraps the call in a timeout, kills the child on cancellation, and the
  evaluation runner labels a deadline kill `timeout` rather than `error` so
  infrastructure slowness is never read as the model answering wrongly.

## Alternatives considered

- Local Ollama pair: impossible, 4.1 GB free disk.
- A free OpenAI-compatible endpoint (OpenRouter or Groq free tier): one free signup, no card, real
  per-token usage, sub-second latency. This would make G5 and the latency numbers clean. Rejected
  for now by the maintainer's choice of a zero-key build; `providers/openai_compatible.py` is
  still implemented against the frozen interface, so adding a key later is a config change and a
  rerun, not a rewrite.
- `--input-format stream-json` in one long-lived process: amortises the preamble, but turns then
  share conversation context, which contaminates independent prompts. Rejected for labeling.
