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


# --- calibration and metrics -------------------------------------------------

import numpy as np  # noqa: E402
from sklearn import metrics as skm  # noqa: E402

from app.router import calibration as C  # noqa: E402


def test_brier_and_ece_known_values() -> None:
    assert C.brier([0.9, 0.1], [1, 0]) == pytest.approx(0.01)
    assert C.ece([0.9] * 10, [1] * 9 + [0]) == pytest.approx(0.0)
    assert C.ece([1.0, 1.0], [0, 0]) == pytest.approx(1.0)


def test_auroc_and_average_precision_match_sklearn_including_ties() -> None:
    rng = np.random.default_rng(7)
    p = np.round(rng.random(200), 1)  # rounding forces many ties
    y = (rng.random(200) < 0.4).astype(int)
    assert C.auroc(p, y) == pytest.approx(skm.roc_auc_score(y, p))
    assert C.average_precision(p, y) == pytest.approx(skm.average_precision_score(y, p))


def test_auroc_is_undefined_with_one_class() -> None:
    assert math.isnan(C.auroc([0.2, 0.9], [1, 1]))
    assert math.isnan(C.average_precision([0.2, 0.9], [0, 0]))


def test_confusion_matrix_and_risk_coverage() -> None:
    p, y = [0.9, 0.8, 0.3, 0.2], [1, 0, 1, 0]
    assert C.confusion(p, y, 0.5) == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    curve = C.risk_coverage(p, y)
    assert curve[0] == (0.25, 0.0)  # most confident prediction is right: no risk at 25%
    assert curve[-1] == (1.0, 0.5)  # everything attempted: base failure rate


def test_platt_recovers_a_miscalibrated_monotone_score() -> None:
    rng = np.random.default_rng(3)
    z = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(2.0 * z - 0.5)))).astype(int)
    scaler = C.fit_platt(z, y)
    assert scaler.a == pytest.approx(2.0, abs=0.25)
    assert scaler.b == pytest.approx(-0.5, abs=0.25)
    assert all(0.0 < scaler.apply(v) < 1.0 for v in (-50.0, 0.0, 50.0))


def test_platt_refuses_a_single_class_calibration_set() -> None:
    with pytest.raises(C.CalibrationError, match="both classes"):
        C.fit_platt([0.1, 0.2, 0.3], [1, 1, 1])


def test_platt_round_trips_through_a_dict() -> None:
    s = C.PlattScaler(a=1.5, b=-0.25)
    assert C.PlattScaler.from_dict(s.to_dict()) == s


def test_isotonic_is_only_eligible_with_enough_samples() -> None:
    assert C.calibration_method(120) == "platt"
    assert C.calibration_method(C.ISOTONIC_MIN_SAMPLES) == "isotonic_eligible"


def _rows(n: int = 8) -> dict[str, list[float]]:
    # Higher p really does mean small succeeds; strong is always correct, 20x the price.
    p = [0.95, 0.9, 0.85, 0.8, 0.4, 0.3, 0.2, 0.1][:n]
    y = [1, 1, 1, 1, 0, 1, 0, 0][:n]
    return {
        "p": p,
        "y": y,
        "cs": [1.0] * n,
        "cx": [20.0] * n,
        "ls": [1.0] * n,
        "lx": [2.0] * n,
        "qx": [1.0] * n,
    }


def test_tau_is_fit_to_minimise_cost_under_the_quality_floor() -> None:
    r = _rows()
    fit = C.fit_tau(
        r["p"],
        r["y"],
        r["cs"],
        r["cx"],
        r["ls"],
        r["lx"],
        r["qx"],
        judge_catch_rate=0.0,
        quality_floor_rel=1.0,
        max_latency_ratio=2.0,
    )
    # With no judge catching failures, serving p=0.3 (y=1) is free but p=0.4 (y=0) breaks the
    # floor, so the cheapest feasible tau admits exactly the four confident rows.
    assert fit.feasible is True
    assert 0.4 < fit.tau <= 0.8
    assert fit.quality_retention == pytest.approx(1.0)
    assert fit.expected_cost < fit.baseline_cost


def test_tau_is_infinite_when_no_threshold_meets_the_floor() -> None:
    r = _rows()
    r["y"] = [0.0] * 8
    fit = C.fit_tau(
        r["p"],
        r["y"],
        r["cs"],
        r["cx"],
        r["ls"],
        r["lx"],
        r["qx"],
        judge_catch_rate=0.0,
        quality_floor_rel=1.0,
        max_latency_ratio=2.0,
    )
    assert math.isinf(fit.tau)
    assert fit.expected_cost == fit.baseline_cost


def test_a_perfect_judge_lowers_tau_but_a_latency_cap_can_veto_every_attempt() -> None:
    r = _rows()
    cheap = C.fit_tau(
        r["p"],
        r["y"],
        r["cs"],
        r["cx"],
        r["ls"],
        r["lx"],
        r["qx"],
        judge_catch_rate=1.0,
        quality_floor_rel=1.0,
        max_latency_ratio=10.0,
    )
    # Attempting p=0.3 (y=1) is worth the failed p=0.4 draft; attempting p<=0.2 is not.
    assert cheap.tau == pytest.approx(0.3)
    tight = C.fit_tau(
        r["p"],
        r["y"],
        r["cs"],
        r["cx"],
        r["ls"],
        r["lx"],
        r["qx"],
        judge_catch_rate=1.0,
        quality_floor_rel=1.0,
        max_latency_ratio=0.7,
    )
    assert math.isinf(tight.tau)  # every attempt pushes mean latency above 0.75x of strong-only


# --- models and artifacts ----------------------------------------------------

import lightgbm as lgb  # noqa: E402

from app.router import artifacts as A  # noqa: E402
from app.router import classifier as M  # noqa: E402


def test_constant_model_scores_its_base_rate() -> None:
    model = M.ConstantModel(p=0.7)
    assert M.CalibratedModel(model, C.PlattScaler(1.0, 0.0)).predict_proba([0.0] * 18) == (
        pytest.approx(0.7)
    )


def test_token_count_heuristic_is_monotone_decreasing_in_length() -> None:
    model = M.TokenCountModel()
    short, long_ = [10.0] + [0.0] * 17, [1000.0] + [0.0] * 17
    assert model.score(short) > model.score(long_)


def test_linear_model_standardises_then_applies_coefficients() -> None:
    model = M.LinearModel(mean=[1.0, 2.0], scale=[2.0, 4.0], coef=[0.5, -1.0], intercept=0.25)
    assert model.score([3.0, 6.0]) == pytest.approx(0.5 * 1.0 - 1.0 * 1.0 + 0.25)
    assert M.model_from_doc(model.to_doc()) == model


def test_lightgbm_model_round_trips_as_text_never_pickle() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 4))
    y = (x[:, 0] + 0.2 * rng.normal(size=300) > 0).astype(int)
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 5, "verbosity": -1, "seed": 1},
        lgb.Dataset(x, label=y),
        num_boost_round=20,
    )
    model = M.LightGbmModel(model_str=booster.model_to_string())
    doc = model.to_doc()
    assert doc["kind"] == "lightgbm_text"
    json.dumps(doc)  # plain JSON, no binary payload
    again = M.model_from_doc(doc)
    row = list(x[0])
    assert again.score(row) == pytest.approx(model.score(row))
    assert model.score(list(x[y == 1][0])) > model.score(list(x[y == 0][0]))


def test_unknown_model_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="kind"):
        M.model_from_doc({"kind": "pickle", "blob": "00"})


def test_ood_envelope_counts_features_outside_the_expanded_training_range() -> None:
    rows = [[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]]
    env = M.fit_envelope(rows, margin=0.5)
    assert env.violations([1.0, 20.0]) == 0
    assert env.violations([2.9, 20.0]) == 0  # inside hi + 0.5 * range
    assert env.violations([3.5, 20.0]) == 1
    assert env.violations([-5.0, 99.0]) == 2


def _artifact_doc(vocab: F.DomainVocab) -> dict[str, object]:
    return {
        "status": "pilot",
        "model": M.ConstantModel(p=0.5).to_doc(),
        "scaler": C.PlattScaler(1.0, 0.0).to_dict(),
        "tau": 0.6,
        "envelope": {"lo": [0.0] * 18, "hi": [1.0] * 18, "margin": 0.5},
        "feature_schema_hash": F.FEATURE_SCHEMA_HASH,
        "vocab_sha256": vocab.sha256,
    }


def test_artifact_round_trips_and_verifies_hashes(tmp_path: Path) -> None:
    vocab = F.fit_domain_vocab(["a b", "a b"], min_df=2)
    A.save_artifact(tmp_path, _artifact_doc(vocab), vocab)
    loaded = A.load_artifact(tmp_path)
    assert loaded.status == "pilot"
    assert loaded.tau == 0.6
    assert loaded.vocab == vocab
    assert len(loaded.sha256) == 64
    assert loaded.predict([0.0] * 18) == pytest.approx(0.5)


def test_artifact_load_rejects_edits_and_a_stale_feature_schema(tmp_path: Path) -> None:
    vocab = F.fit_domain_vocab(["a b", "a b"], min_df=2)
    A.save_artifact(tmp_path, _artifact_doc(vocab), vocab)
    path = tmp_path / "router_model.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["tau"] = 0.01  # someone lowered the threshold by hand
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        A.load_artifact(tmp_path)

    stale = _artifact_doc(vocab) | {"feature_schema_hash": "0" * 64}
    A.save_artifact(tmp_path, stale, vocab)
    with pytest.raises(ValueError, match="feature schema"):
        A.load_artifact(tmp_path)
