---
description: Run and report the semantic cache adversarial suite (gate G3).
---
Run the cache adversarial suite in `backend/tests/test_cache_isolation.py`. Report: false-hit numerator and denominator over eligible negative pairs, valid paraphrase recall, cache hit rate, and the rejection reason histogram. The negative set must hold 100 or more pairs and the paraphrase set 50 or more, in disjoint held-out groups, covering negation, antonyms, numeric and unit swaps, same name different entity, changed system prompt, tool or schema mismatch, temporal queries, PII and tenant isolation, Unicode and whitespace.

Confirm for every approximate candidate above the retrieval threshold that both NLI directions ran and that no high-cosine bypass exists. Zero observed false hits is not proof of zero risk: say so in the report. Separate cold/unique from warm/repeated workloads and never count duplicated test prompts as savings.
