"""Track B, J03: features, calibration, models, labels, policy.

Features are pure and deterministic, so these tests pin exact values. One test per feature.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
from pathlib import Path

import pytest

from app.router import features as F

# --- helpers -----------------------------------------------------------------


def one(text: str, vocab: F.DomainVocab | None = None) -> F.FeatureResult:
    return F.extract_features([{"role": "user", "content": text}], vocab)


def val(result: F.FeatureResult, name: str) -> float:
    return result.as_dict()[name]


# --- schema ------------------------------------------------------------------


def test_exactly_the_eighteen_prd_features_in_order() -> None:
    assert F.FEATURE_NAMES == (
        "token_count",
        "char_count",
        "unique_token_ratio",
        "char_entropy",
        "message_count",
        "max_message_tokens",
        "fenced_code_block_count",
        "code_token_fraction",
        "bracket_nesting_max",
        "indentation_depth_max",
        "json_schema_marker_count",
        "number_count",
        "math_operator_density",
        "question_count",
        "imperative_verb_count",
        "reasoning_keyword_count",
        "step_marker_count",
        "domain_tfidf_aggregate",
    )
    assert len(one("hello").values) == 18


def test_schema_hash_is_a_sha256_of_the_pinned_manifest() -> None:
    manifest = F.schema_manifest()
    assert manifest["normalization_version"] == F.NORMALIZATION_VERSION
    assert manifest["tokenizer_version"] == F.TOKENIZER_VERSION
    assert manifest["features"] == list(F.FEATURE_NAMES)
    blob = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == F.FEATURE_SCHEMA_HASH


# --- normalization and tokenizer ---------------------------------------------


def test_normalization_nfkc_newlines_and_control_characters() -> None:
    assert F.normalize_text("ｆｕｌｌ") == "full"
    assert F.normalize_text("a\r\nb\rc") == "a\nb\nc"
    assert F.normalize_text("a\x00b\x07c") == "abc"
    assert F.normalize_text("tab\tkept") == "tab\tkept"


def test_tokenizer_is_word_runs_and_single_punctuation() -> None:
    assert F.tokenize("Hello, world! 3.14") == ["Hello", ",", "world", "!", "3", ".", "14"]


# --- one test per feature ----------------------------------------------------


def test_f01_token_count() -> None:
    assert val(one("Hello, world! 3.14"), "token_count") == 7


def test_f02_char_count_is_after_normalization() -> None:
    assert val(one("abc\r\ndef"), "char_count") == 7


def test_f03_unique_token_ratio() -> None:
    assert val(one("a a b b"), "unique_token_ratio") == 0.5
    assert val(one("A a"), "unique_token_ratio") == 0.5  # case-folded


def test_f04_char_entropy_bits() -> None:
    assert val(one("ab"), "char_entropy") == pytest.approx(1.0)
    assert val(one("aaaa"), "char_entropy") == 0.0


def test_f05_message_count() -> None:
    msgs = [{"role": r, "content": "x"} for r in ("system", "user", "assistant")]
    assert F.extract_features(msgs).as_dict()["message_count"] == 3


def test_f06_max_message_tokens() -> None:
    msgs = [{"role": "user", "content": "a b c"}, {"role": "user", "content": "d"}]
    assert F.extract_features(msgs).as_dict()["max_message_tokens"] == 3


def test_f07_fenced_code_blocks_count_terminated_and_unterminated() -> None:
    assert val(one("```py\nx\n```\ntext\n```\ny\n```"), "fenced_code_block_count") == 2
    assert val(one("```\nx"), "fenced_code_block_count") == 1
    assert val(one("no code"), "fenced_code_block_count") == 0


def test_f08_code_token_fraction_fenced_span_and_lexicon() -> None:
    # 11 tokens, 9 of them inside the fenced span (the six backticks, x, =, 1).
    assert val(one("hello ```x = 1``` bye"), "code_token_fraction") == pytest.approx(9 / 11)
    assert val(one("return def"), "code_token_fraction") == 1.0
    assert val(one("plain english words"), "code_token_fraction") == 0.0


def test_f09_bracket_nesting_max_ignores_unmatched_closers() -> None:
    assert val(one("f(a[b{c}])"), "bracket_nesting_max") == 3
    assert val(one(")))("), "bracket_nesting_max") == 1


def test_f10_indentation_depth_max_tabs_are_four_columns() -> None:
    assert val(one("a\n    b\n\t\tc"), "indentation_depth_max") == 2
    assert val(one("a\n  b"), "indentation_depth_max") == 1
    assert val(one("flat"), "indentation_depth_max") == 0


def test_f11_json_schema_marker_count() -> None:
    text = 'Return JSON matching this JSON schema: {"type": "object", "required": ["a"]}'
    assert val(one(text), "json_schema_marker_count") == 4


def test_f12_number_count() -> None:
    assert val(one("Between 3 and 4.5, add 1,000 to x2"), "number_count") == 3


def test_f13_math_operator_density() -> None:
    assert val(one("1 + 2 = 3"), "math_operator_density") == pytest.approx(2 / 9)
    assert val(one("a well-known fact"), "math_operator_density") == 0.0
    assert val(one("5 - 3"), "math_operator_density") == pytest.approx(1 / 5)


def test_f14_question_count_includes_fullwidth() -> None:
    assert val(one("Why? What?"), "question_count") == 2
    assert val(one("Why？"), "question_count") == 1


def test_f15_imperative_verb_count_only_at_sentence_or_item_start() -> None:
    text = "Write a function. Then explain it.\n- List items"
    assert val(one(text), "imperative_verb_count") == 2
    assert val(one("I will write it and list them"), "imperative_verb_count") == 0


def test_f16_reasoning_keyword_count() -> None:
    text = "Prove step by step that, at most 3, without using X. Do not guess."
    assert val(one(text), "reasoning_keyword_count") == 5


def test_f17_step_marker_count() -> None:
    text = "1. a\n2) b\n- c\n* d\nStep 3: e\nplain"
    assert val(one(text), "step_marker_count") == 5


def test_f18_domain_tfidf_aggregate_uses_train_only_vocab() -> None:
    vocab = F.fit_domain_vocab(["alpha beta", "alpha gamma", "beta gamma delta"], min_df=2)
    assert set(vocab.idf) == {"alpha", "beta", "gamma"}  # delta has df 1: dropped
    idf_alpha = math.log(4 / 3) + 1.0
    assert vocab.idf["alpha"] == pytest.approx(idf_alpha)
    got = val(one("alpha delta", vocab), "domain_tfidf_aggregate")
    assert got == pytest.approx(0.5 * idf_alpha)


def test_f18_without_a_vocab_is_zero_and_flagged() -> None:
    result = one("alpha delta")
    assert val(result, "domain_tfidf_aggregate") == 0.0
    assert result.vocab_missing is True


def test_vocab_hash_is_stable_and_round_trips() -> None:
    docs = ["alpha beta", "alpha gamma", "beta gamma delta"]
    a = F.fit_domain_vocab(docs, min_df=2)
    b = F.fit_domain_vocab(list(reversed(docs)), min_df=2)
    assert a.sha256 == b.sha256
    again = F.DomainVocab.from_json(a.to_json())
    assert again == a
    assert F.DomainVocab.from_json(a.to_json()).sha256 == a.sha256


def test_vocab_load_rejects_a_tampered_hash() -> None:
    vocab = F.fit_domain_vocab(["a b", "a b"], min_df=2)
    doc = json.loads(vocab.to_json())
    doc["idf"]["a"] = 99.0
    with pytest.raises(ValueError, match="hash"):
        F.DomainVocab.from_json(json.dumps(doc))


# --- missing, empty, bounded -------------------------------------------------


@pytest.mark.parametrize(
    "messages",
    [
        None,
        [],
        [{"role": "user", "content": ""}],
        [{"role": "user"}],
        [{"content": None}],
        "x",
        [3],
    ],
)
def test_missing_or_empty_input_is_all_zeros_and_flagged(messages: object) -> None:
    result = F.extract_features(messages)  # type: ignore[arg-type]
    assert result.values == (0.0,) * 18
    assert result.empty is True
    assert result.truncated is False


def test_input_is_bounded_in_characters_and_messages() -> None:
    big = F.extract_features([{"role": "user", "content": "x" * 100_000}])
    assert big.truncated is True
    assert big.as_dict()["char_count"] == F.MAX_INPUT_CHARS
    many = F.extract_features([{"role": "user", "content": "x"}] * 200)
    assert many.truncated is True
    assert many.as_dict()["message_count"] == F.MAX_MESSAGES


# --- purity and determinism --------------------------------------------------


def test_extraction_is_deterministic() -> None:
    text = "Write code:\n```py\ndef f(x):\n    return x + 1\n```\nWhy?"
    assert one(text).values == one(text).values


def test_extraction_does_no_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("feature extraction attempted I/O")

    monkeypatch.setattr(builtins, "open", boom)
    monkeypatch.setattr("socket.socket", boom)
    assert one("Write 3 words?").values


def test_features_module_imports_only_pure_stdlib() -> None:
    tree = ast.parse(Path(F.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    allowed = {
        "__future__",
        "hashlib",
        "json",
        "math",
        "re",
        "unicodedata",
        "collections",
        "dataclasses",
        "typing",
    }
    assert imported <= allowed, imported - allowed
