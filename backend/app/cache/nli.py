"""The NLI boundary for approximate cache hits.

`NliScorer.score(premise, hypothesis)` returns calibrated-looking probabilities for one
direction. The semantic cache calls it in BOTH directions for every candidate.

Two implementations, and the difference is never to be blurred:

* `OnnxNliScorer` is a real NLI cross-encoder (pinned `cross-encoder/nli-deberta-v3-xsmall`,
  dynamically quantized ONNX). It is a learned model: it scores textual entailment between
  two sentences. It is NOT a factuality check and is not described as one anywhere.
* `ExactTextFallbackScorer` is NOT an NLI model. It is a deterministic conservative stand-in
  used only when the ONNX files are absent. It reports entailment only for texts that are
  identical after trivial normalization, and rejects everything else. It is labelled as such
  in its `kind`, and that label is copied into every cache verdict reason it influences.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.cache.models import NLI_LABELS, NLI_REPO, NLI_REVISION, model_root

NLI_MAX_TOKENS = 256


@dataclass(frozen=True)
class NliScores:
    entailment: float
    contradiction: float
    neutral: float


class NliScorer(Protocol):
    name: str
    kind: str  # "nli_model" or "NOT_NLI_exact_text_fallback"

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NliScores]: ...


class OnnxNliScorer:
    kind = "nli_model"

    def __init__(self, directory: Path | None = None, *, threads: int = 2) -> None:
        base = directory or model_root() / "nli"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(base / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self._tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        self._tok.enable_truncation(max_length=NLI_MAX_TOKENS)
        self._tok.enable_padding(pad_id=0, pad_token="[PAD]")  # noqa: S106
        self.name = f"{NLI_REPO}@{NLI_REVISION[:12]}:onnx-quint8"
        self._order = {label: i for i, label in enumerate(NLI_LABELS)}

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        enc = self._tok.encode_batch(pairs)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        logits = self._session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        return [
            NliScores(
                entailment=float(p[self._order["entailment"]]),
                contradiction=float(p[self._order["contradiction"]]),
                neutral=float(p[self._order["neutral"]]),
            )
            for p in probs
        ]


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", folded)).strip()


class ExactTextFallbackScorer:
    """NOT an NLI model. See the module docstring. Rejects whenever it cannot verify."""

    kind = "NOT_NLI_exact_text_fallback"
    name = "NOT-AN-NLI-MODEL:exact-normalized-text-match"

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[NliScores]:
        same = [_normalize(a) == _normalize(b) for a, b in pairs]
        return [NliScores(1.0, 0.0, 0.0) if ok else NliScores(0.0, 0.0, 1.0) for ok in same]
