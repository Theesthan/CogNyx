# CogNyx

An OpenAI-compatible inference gateway that serves the cheapest model which provably passes, and
prices every decision honestly.

Four layers sit between a request and a model:

1. **Exact cache**, keyed on tenant scope plus the full canonical request.
2. **Guarded semantic cache**: embeddings plus entity checks plus bidirectional NLI entailment on
   every candidate. No high-cosine bypass.
3. **Calibrated router**: 18 deterministic features predict whether the small model will succeed.
4. **Verified cascade**: the small model's draft is buffered, checked by hard validators and a
   judge, and either accepted or escalated to the strong model. A rejected draft is discarded,
   never served.

Every attempt, including a rejected draft, lands in an append-only cost ledger.

## Status

Scaffolding. No benchmark has been run. **Every quantitative target in `docs/PRD.md` is a
hypothesis, not a result.** Numbers appear here only once measured, with their denominators,
sample counts, execution mode and confidence intervals.

## Read next

- `docs/PRD.md` : the specification, and the source of truth.
- `CLAUDE.md` : prime directives, the umbrella build plan, stack and conventions.
