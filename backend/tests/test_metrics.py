"""Telemetry (PRD J05): low-cardinality Prometheus metrics, OTel spans, a bounded
non-blocking queue that reports what it drops. Written before metrics.py."""

from __future__ import annotations

import time

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.analytics.metrics import (
    ALLOWED_LABELS,
    GENAI_SEMCONV_VERSION,
    STAGE_OVERLAP_NOTE,
    AttemptEvent,
    Metrics,
    RequestEvent,
    TelemetryPipeline,
    Tracing,
)


def req_event(i: int = 0, **kw: object) -> RequestEvent:
    base: dict[str, object] = {
        "request_id": f"req_{i}",
        "mode": "replay",
        "route": "strong",
        "cache_result": "miss",
        "outcome": "ok",
        "error_code": None,
        "escalated": False,
        "accepted_small": False,
        "stage_ms": {"cache": 1.0, "router": 2.0, "strong": 50.0},
        "total_ms": 60.0,
        "ttft_ms": None,
        "finished_at": 100.0 + i,
    }
    base.update(kw)
    return RequestEvent(**base)  # type: ignore[arg-type]


def attempt_event(**kw: object) -> AttemptEvent:
    base: dict[str, object] = {
        "mode": "replay",
        "role": "strong_direct",
        "status": "ok",
        "duration_ms": 50.0,
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": None,
        "usage_source": "fixture",
    }
    base.update(kw)
    return AttemptEvent(**base)  # type: ignore[arg-type]


def label_names(m: Metrics) -> set[str]:
    names: set[str] = set()
    for family in m.registry.collect():
        for sample in family.samples:
            names.update(sample.labels)
    return names


def series_count(m: Metrics) -> int:
    return sum(len(f.samples) for f in m.registry.collect())


# --- low cardinality ---------------------------------------------------------


def test_request_ids_and_tenants_never_become_metric_labels() -> None:
    m = Metrics()
    m.record_request(req_event(1))
    names = label_names(m)
    assert {"request_id", "tenant", "tenant_scope", "attempt_id"}.isdisjoint(names)
    assert names <= ALLOWED_LABELS | {"le"}


def test_series_count_does_not_grow_with_request_volume() -> None:
    m = Metrics()
    m.record_request(req_event(0))
    baseline = series_count(m)
    for i in range(1, 500):
        m.record_request(req_event(i))
    assert series_count(m) == baseline


def test_unknown_label_values_collapse_to_other() -> None:
    m = Metrics()
    m.record_request(
        req_event(0, route="surprise-route", stage_ms={"made_up_stage": 5.0}, error_code="boom")
    )
    text = m.exposition().decode()
    assert "surprise-route" not in text and "made_up_stage" not in text
    assert 'route="other"' in text and 'stage="other"' in text


def test_exposition_is_prometheus_text_with_the_mode_label() -> None:
    m = Metrics()
    m.record_request(req_event(0))
    m.record_attempt(attempt_event())
    text = m.exposition().decode()
    assert "cognyx_requests_total" in text and 'mode="replay"' in text
    assert "cognyx_attempts_total" in text
    assert "cognyx_stage_duration_seconds_bucket" in text


def test_unknown_provider_cost_is_counted_not_added_as_zero() -> None:
    m = Metrics()
    m.record_attempt(attempt_event(cost_usd=None, usage_source="provider"))
    m.record_attempt(attempt_event(cost_usd=0.5, usage_source="provider", mode="live"))
    text = m.exposition().decode()
    assert 'cognyx_cost_unknown_attempts_total{mode="replay"} 1.0' in text
    assert 'cognyx_provider_cost_usd_total{mode="live",usage_source="provider"} 0.5' in text


# --- JSON snapshot -----------------------------------------------------------


def test_snapshot_has_rates_with_denominators_and_quantiles() -> None:
    m = Metrics()
    for i in range(10):
        m.record_request(
            req_event(
                i,
                route="small" if i < 6 else "strong",
                accepted_small=i < 4,
                escalated=4 <= i < 6,
                cache_result="hit_exact" if i == 9 else "miss",
                total_ms=10.0 + i,
            )
        )
    snap = m.snapshot()
    assert snap["requests"] == 10
    assert snap["accepted_rate"]["numerator"] == 4 and snap["accepted_rate"]["denominator"] == 6
    assert snap["escalated_rate"]["numerator"] == 2
    assert snap["cache_hit_rate"]["denominator"] == 10
    assert snap["completion_latency_ms"]["n"] == 10
    assert snap["completion_latency_ms"]["descriptive_only"] is True
    assert snap["stage_ms"]["strong"]["p50"] == 50.0
    assert STAGE_OVERLAP_NOTE in snap["notes"]


def test_snapshot_with_no_samples_has_no_numbers_at_all() -> None:
    snap = Metrics().snapshot()
    assert snap["requests"] == 0
    assert snap["accepted_rate"]["value"] is None
    assert snap["completion_latency_ms"]["p50"] is None
    assert snap["throughput_rps"] is None
    assert snap["stage_ms"] == {}


def test_false_hit_audit_rate_needs_audited_samples() -> None:
    m = Metrics()
    m.record_request(req_event(0, cache_result="hit_semantic", false_hit_audit="correct"))
    m.record_request(req_event(1, cache_result="hit_semantic", false_hit_audit="false_hit"))
    m.record_request(req_event(2, cache_result="hit_semantic"))  # never audited
    snap = m.snapshot()
    assert snap["false_hit_audit_rate"]["numerator"] == 1
    assert snap["false_hit_audit_rate"]["denominator"] == 2  # unaudited are not "correct"


def test_ttft_is_only_recorded_when_a_token_was_actually_emitted() -> None:
    m = Metrics()
    m.record_request(req_event(0, ttft_ms=None))
    m.record_request(req_event(1, ttft_ms=12.0))
    assert m.snapshot()["ttft_ms"]["n"] == 1


def test_stage_overlap_caveat_is_stated_in_code() -> None:
    assert "do not sum" in STAGE_OVERLAP_NOTE


# --- bounded, non-blocking pipeline ------------------------------------------


def test_full_queue_drops_and_reports_without_blocking() -> None:
    m = Metrics()
    pipe = TelemetryPipeline(m, maxsize=5)
    start = time.perf_counter()
    accepted = [pipe.submit(req_event(i)) for i in range(50)]
    elapsed = time.perf_counter() - start
    assert accepted.count(True) == 5
    assert pipe.dropped == 45
    assert elapsed < 0.5  # a bounded enqueue, never a wait
    pipe.drain()
    assert m.snapshot()["requests"] == 5
    assert m.snapshot()["telemetry_dropped"] == 45


def test_dropped_count_reaches_the_prometheus_exposition() -> None:
    m = Metrics()
    pipe = TelemetryPipeline(m, maxsize=1)
    pipe.submit(req_event(0))
    pipe.submit(req_event(1))
    pipe.drain()
    assert "cognyx_telemetry_dropped_total 1.0" in m.exposition().decode()


def test_background_worker_drains_and_stops_cleanly() -> None:
    m = Metrics()
    pipe = TelemetryPipeline(m, maxsize=100)
    pipe.start()
    for i in range(20):
        pipe.submit(req_event(i))
    deadline = time.time() + 2
    while m.snapshot()["requests"] < 20 and time.time() < deadline:
        time.sleep(0.01)
    pipe.stop()
    assert m.snapshot()["requests"] == 20


def test_gauges_for_concurrency_and_queue_depth() -> None:
    m = Metrics()
    m.set_load(in_flight=3, queue_depth=7)
    text = m.exposition().decode()
    assert "cognyx_in_flight 3.0" in text and "cognyx_queue_depth 7.0" in text


# --- OpenTelemetry -----------------------------------------------------------


def make_tracing() -> tuple[Tracing, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return Tracing(provider), exporter


def test_a_span_per_stage_and_per_attempt_carry_the_request_id() -> None:
    tracing, exporter = make_tracing()
    with tracing.request_span("req_42", mode="replay"):
        with tracing.stage_span("cache"):
            pass
        with tracing.attempt_span("small_draft", model_id="claude-haiku-5-5", mode="replay"):
            pass
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"cognyx.request", "cognyx.stage.cache", "cognyx.attempt.small_draft"} <= set(spans)
    assert spans["cognyx.request"].attributes["cognyx.request_id"] == "req_42"  # type: ignore[index]
    assert spans["cognyx.request"].attributes["cognyx.execution_mode"] == "replay"  # type: ignore[index]
    child = spans["cognyx.stage.cache"]
    assert child.parent is not None
    assert child.parent.span_id == spans["cognyx.request"].context.span_id


def test_attempt_span_uses_genai_attributes_and_pins_the_convention_version() -> None:
    tracing, exporter = make_tracing()
    with tracing.attempt_span("strong_direct", model_id="claude-sonnet-5-5", mode="live") as span:
        tracing.set_usage(span, input_tokens=7, output_tokens=3)
    (s,) = exporter.get_finished_spans()
    attrs = s.attributes or {}
    assert attrs["gen_ai.request.model"] == "claude-sonnet-5-5"
    assert attrs["gen_ai.usage.input_tokens"] == 7
    assert attrs["gen_ai.usage.output_tokens"] == 3
    assert attrs["cognyx.genai_semconv_version"] == GENAI_SEMCONV_VERSION


def test_span_records_errors_without_exposing_prompt_text() -> None:
    tracing, exporter = make_tracing()
    with pytest.raises(RuntimeError), tracing.stage_span("router"):
        msg = "boom"
        raise RuntimeError(msg)
    (s,) = exporter.get_finished_spans()
    assert s.status.is_ok is False
    assert not any("prompt" in k for k in (s.attributes or {}))
