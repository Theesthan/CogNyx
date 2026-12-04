# Rule: tenancy is a hard wall

Always on. Applies to `cache/`, `auth.py`, `policies.py`, `analytics/` and every API handler.

- The exact cache key is a SHA-256 over a canonical serialization that **includes tenant and
  authorization scope**, the full ordered messages, the system prompt and its version, the model
  alias and the actual model and policy version, generation parameters, the output schema, tool
  definitions, locale and the freshness epoch. Zero cross-tenant reuse, ever.
- Eligibility is checked **before lookup and again before write and before serve**. Bypass the
  cache for user-specific secrets or PII, time-sensitive queries, mutating or tool requests,
  unsupported modalities, creative or random sampling, and any uncertain classification.
- Semantic reuse at P0 is restricted to opt-in, stateless, single-user text under a fixed system
  prompt and a compatible task and schema. Everything else is exact-only if safe, or bypass.
  Tenant opt-in plus a strict task allowlist are the primary protection: sensitive-data detection
  is imperfect and is never the only guard.
- Never cache an error, a partial response or an unverified output.
- Every approximate candidate above the retrieval threshold runs both NLI directions. There is no
  high-cosine bypass. Entity mismatch (numbers, units, dates, identifiers, code strings, paths,
  operators, negation markers) or uncertain extraction rejects the candidate.
- Traces and metrics are tenant-scoped. Request IDs go in traces, never in metric labels. No raw
  prompt text in logs by default. Per-tenant retention, deletion and a cache kill switch.
- Treat a cached entry as untrusted input on read: validate against the current schema and policy
  before returning it.
