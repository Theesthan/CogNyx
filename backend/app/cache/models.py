"""Pinned ONNX model files for the semantic cache: where they live, how to verify them, how
to fetch them. Weights are never committed (the .gitignore excludes them); the pins below
are the single source of truth and `artifacts/embedding/MANIFEST.json` mirrors them.

    python -m app.cache.models        # fetch anything missing, then verify every hash

No torch, transformers or sentence-transformers: ONNX Runtime plus the `tokenizers` library
only, which is a disk-budget decision (see CLAUDE.md section 4 and the Track A brief).
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from app.config import REPO_ROOT

EMBED_REPO = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
NLI_REPO = "cross-encoder/nli-deberta-v3-xsmall"
NLI_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
ALLOWED_HOST = "https://huggingface.co/"


@dataclass(frozen=True)
class PinnedFile:
    path: str  # relative to the model root
    repo: str
    revision: str
    remote_path: str
    sha256: str


PINNED: tuple[PinnedFile, ...] = (
    PinnedFile(
        "minilm/model.onnx", EMBED_REPO, EMBED_REVISION, "onnx/model.onnx",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ),
    PinnedFile(
        "minilm/tokenizer.json", EMBED_REPO, EMBED_REVISION, "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    PinnedFile(
        "nli/model.onnx", NLI_REPO, NLI_REVISION, "onnx/model_quint8_avx2.onnx",
        "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337",
    ),
    PinnedFile(
        "nli/tokenizer.json", NLI_REPO, NLI_REVISION, "tokenizer.json",
        "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    ),
    PinnedFile(
        "nli/config.json", NLI_REPO, NLI_REVISION, "config.json",
        "8d9f07bf7ba54a6fc3b1962483056f94c39dcf188db4cf61843e1c88f94b2342",
    ),
)  # fmt: skip

# Label order of the pinned NLI head, from its config.json id2label.
NLI_LABELS = ("contradiction", "entailment", "neutral")


def model_root() -> Path:
    override = os.environ.get("COGNYX_MODEL_DIR")
    return Path(override) if override else REPO_ROOT / "artifacts" / "embedding"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def models_present(root: Path | None = None) -> bool:
    base = root or model_root()
    return all((base / f.path).is_file() for f in PINNED)


def verify(root: Path | None = None) -> list[str]:
    """Hash mismatches or missing files, as human-readable problems. Empty means verified."""
    base = root or model_root()
    problems: list[str] = []
    for f in PINNED:
        target = base / f.path
        if not target.is_file():
            problems.append(f"missing {f.path}")
        elif sha256_file(target) != f.sha256:
            problems.append(f"hash mismatch {f.path}")
    return problems


def fetch(root: Path | None = None) -> None:
    """Download any missing pinned file from the pinned revision, then verify it."""
    import httpx

    base = root or model_root()
    for f in PINNED:
        target = base / f.path
        if target.is_file() and sha256_file(target) == f.sha256:
            continue
        url = f"{ALLOWED_HOST}{f.repo}/resolve/{f.revision}/{f.remote_path}"
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with partial.open("wb") as out:
                for block in resp.iter_bytes(1 << 20):
                    out.write(block)
        if sha256_file(partial) != f.sha256:
            partial.unlink()
            msg = f"downloaded file failed its pinned hash: {f.path}"
            raise RuntimeError(msg)
        partial.replace(target)


def main() -> int:
    fetch()
    problems = verify()
    for line in problems:
        print(line)  # noqa: T201
    print("models verified" if not problems else "MODELS NOT VERIFIED")  # noqa: T201
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
