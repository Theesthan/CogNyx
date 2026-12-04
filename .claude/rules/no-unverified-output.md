# Rule: nothing unverified reaches a client

Always on. Applies to `cascade/`, `providers/`, `main.py` and any streaming path.

- A small-model draft is **buffered** in full until hard validators plus the judge accept it.
  Never stream an SLM draft token by token to a client.
- A rejected draft is **discarded**. It is never served because the strong model then failed.
  No valid response means a typed error (PRD section 4), never a best-effort answer.
- Hard validators run **again** on the final output, whichever model produced it. A strong-model
  response that fails validation returns a typed validation error, not a non-compliant success.
- Real streaming is allowed only on the direct strong route when no full-response validation is
  required. Otherwise buffer and emit the verified output in chunks, and say so in the docs:
  chunked replay of a verified response is not live generation.
- If a stream fails after headers are sent, emit the documented stream error and terminate.
  Never splice another model's content into an open stream.
- Provider outage never demotes a request to an unverified weaker model.
- Default to the strong model for any task the validators cannot check. An uncertain judge, a
  judge timeout or an unsupported constraint means escalate, never accept.
- The judge is not an oracle of factual truth, and NLI is not a factuality check. Do not describe
  either as one in code, comments, docs or UI copy.
