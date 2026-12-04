"""G6: warm p95 of feature extraction plus router prediction (PRD section 6).

Measured: the policy decision for one request, in process, single thread: feature extraction,
the out-of-distribution check, the calibrated model's prediction and the reason code.
EXCLUDED, by the gate's definition: embedding, NLI, any provider call, request parsing and
network. Target: p95 <= 15 ms warm on the reference hardware. A miss is reported as a miss.

Two models are timed, because a pilot model is tiny and would flatter the number:
  1. the pilot artifact in artifacts/router, when one exists (a few trees);
  2. a production-SIZED LightGBM (200 trees, 31 leaves) trained on RANDOM synthetic data.
     It exists ONLY to time a realistically sized model. Its predictions mean nothing and it
     is never written to disk or served.
The hardware is printed with the result because the number is meaningless without it.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402

from app.router import classifier as M  # noqa: E402
from app.router.artifacts import RouterArtifact, load_artifact  # noqa: E402
from app.router.calibration import PlattScaler  # noqa: E402
from app.router.features import FEATURE_NAMES, MAX_INPUT_CHARS, extract_features, fit_domain_vocab  # noqa: E402
from app.router.policy import PolicyConfig, RoutingPolicy  # noqa: E402
from app.schemas import ChatCompletionRequest, ChatMessage, JsonSchemaFormat  # noqa: E402

TARGET_MS = 15.0
WARMUP = 300
REPS = 1500

CODE = "def f(x):\n    return [i * 2 for i in range(x) if i % 3 == 0]\n"
BUCKETS = {
    "short_~20_tokens": "Return JSON with the capital of France and its population in millions.",
    "medium_~1k_chars": (
        f"Write a function and explain step by step why it is correct.\n```python\n{CODE}```\n" * 6
    ),
    "long_~8k_chars": (
        'Summarise 3 things: 1. data {"type": "object"} 2) code ```x = [1, 2]``` '
        "- must not exceed 5 items. Why? How? " * 70
    ),
    "bounded_max_~30k_chars": ("Prove that 12 + 7 = 19, at most once, without errors? " * 560),
}


def make_request(text: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content=text[: MAX_INPUT_CHARS - 1])],
        response_format=JsonSchemaFormat(type="json_object"),
    )


def synthetic_sized_artifact(vocab_texts: list[str]) -> RouterArtifact:
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, len(FEATURE_NAMES)))
    y = (x[:, 0] + x[:, 3] + 0.5 * rng.normal(size=2000) > 0).astype(int)
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 31, "verbosity": -1, "seed": 0, "num_threads": 1},
        lgb.Dataset(x, label=y),
        num_boost_round=200,
    )
    model = M.CalibratedModel(M.LightGbmModel(booster.model_to_string()), PlattScaler(1.0, 0.0))
    wide = M.Envelope(lo=[-1e12] * 18, hi=[1e12] * 18, margin=0.0)
    return RouterArtifact(
        status="trained",
        model=model,
        tau=0.5,
        envelope=wide,
        vocab=fit_domain_vocab(vocab_texts),
        sha256="0" * 64,
        meta={"synthetic_latency_only": True},
    )


def percentile(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def time_calls(fn: Any, reps: int) -> list[float]:
    for _ in range(WARMUP):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        out.append((time.perf_counter_ns() - t0) / 1e6)
    return sorted(out)


def summarise(ms: list[float]) -> dict[str, float]:
    return {
        "n": len(ms),
        "mean_ms": statistics.fmean(ms),
        "p50_ms": percentile(ms, 0.5),
        "p95_ms": percentile(ms, 0.95),
        "p99_ms": percentile(ms, 0.99),
        "max_ms": ms[-1],
    }


def bench_model(label: str, art: RouterArtifact) -> dict[str, Any]:
    policy = RoutingPolicy(PolicyConfig(allow_pilot_artifact=True), artifact=art)
    result: dict[str, Any] = {"model": label, "status": art.status, "buckets": {}}
    mixture: list[float] = []
    for name, text in BUCKETS.items():
        req = make_request(text)
        decide = lambda r=req: policy.decide_with_context(r, None)  # noqa: E731
        ms = time_calls(decide, REPS)
        feats = [{"role": "user", "content": req.messages[0].content}]
        f_ms = time_calls(lambda f=feats: extract_features(f, art.vocab), REPS)
        vec = list(extract_features(feats, art.vocab).values)
        p_ms = time_calls(lambda v=vec: art.predict(v), REPS)
        result["buckets"][name] = {
            "decide": summarise(ms),
            "features_only": summarise(f_ms),
            "predict_only": summarise(p_ms),
            "reason": policy.decide_with_context(req, None).reason,
        }
        mixture.extend(ms)
    result["mixture_equal_weight"] = summarise(sorted(mixture))
    return result


def hardware() -> dict[str, Any]:
    manifest = json.loads((ROOT / "data/manifests/run.json").read_text(encoding="utf-8"))
    return {
        "cpu_reported_by_os": platform.processor(),
        "logical_cores": __import__("os").cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "recorded_in_manifest": manifest["hardware"],
        "note": "single thread, in process, machine otherwise idle was NOT guaranteed",
    }


def write_gate_evidence(doc: dict[str, Any], sized_run: dict[str, Any], sized: float) -> Path:
    """Publish reports/router_latency.json, which scripts/self_evaluation.py reads for G6.

    The detailed artifact stays in artifacts/router/; the gate EVIDENCE belongs in reports/,
    where this repo keeps published numbers. The evidence names the model it timed, because
    the production-sized run carries synthetic weights and a bare millisecond figure would
    read as a measurement of the shipped router.
    """
    mixture = sized_run["mixture_equal_weight"]
    evidence = {
        "gate": "G6",
        "mode": "replay",
        "execution_mode": "replay",
        "p50_ms": mixture["p50_ms"],
        "p95_ms": sized,
        "p99_ms": mixture["p99_ms"],
        "n": mixture["n"],
        "model": sized_run["model"],
        "weights": "synthetic",
        "excluded": doc["excluded"],
        "hardware": doc["hardware"],
        "note": (
            "Feature extraction plus predict only, warm, single thread, in process. The "
            "production-sized model carries SYNTHETIC weights, so this measures the latency "
            "of a model of that SHAPE and never the trained router, which does not exist: "
            "the pilot had insufficient label variance to train one. The machine was not "
            "guaranteed idle, and repeated runs on it have varied by more than 2x."
        ),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = ROOT / "reports" / "router_latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def main() -> int:
    global REPS  # noqa: PLW0603
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts/router")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/router/g6_benchmark.json")
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    REPS = args.reps
    prompts = [
        json.loads(line)["prompt"]
        for line in (ROOT / "data/splits/pilot_prompts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    runs = [
        bench_model(
            "production-sized LightGBM, SYNTHETIC weights (latency only)",
            synthetic_sized_artifact(prompts),
        )
    ]
    if (args.artifact_dir / "router_model.json").exists():
        runs.append(bench_model("pilot artifact (tiny model)", load_artifact(args.artifact_dir)))
    sized = runs[0]["mixture_equal_weight"]["p95_ms"]
    doc = {
        "gate": "G6",
        "target_p95_ms": TARGET_MS,
        "hardware": hardware(),
        "warmup": WARMUP,
        "reps_per_bucket": REPS,
        "runs": runs,
        "verdict_for_production_sized_model": "PASS" if sized <= TARGET_MS else "FAIL",
        "measured_p95_ms_production_sized_mixture": sized,
        "excluded": "embedding, NLI, provider, request parsing, network",
    }
    args.out.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    write_gate_evidence(doc, runs[0], sized)
    print(json.dumps(doc["hardware"], indent=1))
    for run in runs:
        print(f"\n{run['model']} [{run['status']}]")
        for name, b in run["buckets"].items():
            d, f, p = b["decide"], b["features_only"], b["predict_only"]
            print(
                f"  {name:26s} decide p50={d['p50_ms']:.3f} p95={d['p95_ms']:.3f} "
                f"p99={d['p99_ms']:.3f} ms | features p95={f['p95_ms']:.3f} "
                f"predict p95={p['p95_ms']:.3f} | reason={b['reason']}"
            )
        m = run["mixture_equal_weight"]
        print(
            f"  mixture (equal weight)     p50={m['p50_ms']:.3f} p95={m['p95_ms']:.3f} "
            f"p99={m['p99_ms']:.3f} ms  n={m['n']}"
        )
    print(
        f"\nG6 target p95 <= {TARGET_MS} ms: {doc['verdict_for_production_sized_model']} "
        f"(measured {sized:.3f} ms, production-sized model, warm)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
