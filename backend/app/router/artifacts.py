"""Router artifacts on disk: a JSON model document and a JSON vocabulary, each carrying a
SHA-256 over its own canonical content. Loading verifies both hashes and the feature schema
hash, so an edited threshold or a router trained on a different feature definition is refused
rather than silently served. No pickle anywhere.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.router.calibration import PlattScaler
from app.router.classifier import CalibratedModel, Envelope, model_from_doc
from app.router.features import FEATURE_SCHEMA_HASH, DomainVocab

MODEL_FILE = "router_model.json"
VOCAB_FILE = "domain_vocab.json"


def _digest(doc: dict[str, Any]) -> str:
    body = {k: v for k, v in doc.items() if k != "sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RouterArtifact:
    status: str  # "pilot" until a real, adequately sized dataset exists
    model: CalibratedModel
    tau: float
    envelope: Envelope
    vocab: DomainVocab
    sha256: str
    meta: dict[str, Any]

    def predict(self, x: list[float]) -> float:
        return self.model.predict_proba(x)


def save_artifact(directory: Path, doc: dict[str, Any], vocab: DomainVocab) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / VOCAB_FILE).write_text(vocab.to_json(), encoding="utf-8")
    full = {**doc, "sha256": _digest(doc)}
    (directory / MODEL_FILE).write_text(
        json.dumps(full, sort_keys=True, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return str(full["sha256"])


def load_artifact(directory: Path) -> RouterArtifact:
    doc = json.loads((directory / MODEL_FILE).read_text(encoding="utf-8"))
    if _digest(doc) != doc.get("sha256"):
        msg = "router artifact hash mismatch: the file was edited or is corrupt"
        raise ValueError(msg)
    if doc.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
        msg = "feature schema hash differs from this build: retrain the router"
        raise ValueError(msg)
    vocab = DomainVocab.from_json((directory / VOCAB_FILE).read_text(encoding="utf-8"))
    if vocab.sha256 != doc.get("vocab_sha256"):
        msg = "domain vocabulary hash does not match the model document"
        raise ValueError(msg)
    tau = float(doc["tau"]) if doc.get("tau") is not None else float("inf")
    return RouterArtifact(
        status=str(doc["status"]),
        model=CalibratedModel(model_from_doc(doc["model"]), PlattScaler.from_dict(doc["scaler"])),
        tau=tau,
        envelope=Envelope.from_doc(doc["envelope"]),
        vocab=vocab,
        sha256=str(doc["sha256"]),
        meta={k: v for k, v in doc.items() if k not in {"model", "scaler", "envelope"}},
    )
