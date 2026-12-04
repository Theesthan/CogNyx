"""Telemetry (PRD J05): Prometheus-compatible metrics, OpenTelemetry spans, and a bounded
pipeline that never blocks a provider call.

Rules enforced here:

- Metric labels are a closed, low-cardinality set. A request ID, a tenant and an attempt ID
  are NEVER labels (they would create one series per request or tenant). Request IDs live
  in traces. Any value outside its closed set collapses to "other".
- The pipeline queue is bounded. `submit` is a non-blocking enqueue; when the queue is full
  the record is dropped and counted, and the count is published.
- Latency samples are kept per execution mode, so a replay latency is never pooled with a
  live one.
"""

from __future__ import annotations

import queue
import threading
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Literal, get_args

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Span
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from app.analytics.stats import quantile_summary, rate
from app.schemas import AttemptRole, AttemptStatus, ErrorCode, UsageSource

# Pinned by us. The GenAI conventions are in development status, so attribute names can
# change between releases: re-check them against the spec before bumping this value.
GENAI_SEMCONV_VERSION = "1.37.0"

STAGE_OVERLAP_NOTE = (
    "Stage timings do not sum to end-to-end latency when stages overlap, and end-to-end "
    "also includes queueing and serialization that no single stage owns."
)

MODES = ("live", "replay")
ROUTES = ("small", "strong", "cache")
STAGES = (
    "auth",
    "cache",
    "embedding",
    "nli",
    "router",
    "draft",
    "judge",
    "validate",
    "strong",
    "queue",
    "serialize",
)
CACHE_RESULTS = ("hit_exact", "hit_semantic", "miss", "bypass", "error")
OUTCOMES = ("ok", "error")
_ROLES = get_args(AttemptRole)
_STATUSES = get_args(AttemptStatus)
_USAGE_SOURCES = get_args(UsageSource)
_ERROR_CODES = get_args(ErrorCode)

ALLOWED_LABELS = frozenset(
    {
        "mode",
        "route",
        "outcome",
        "role",
        "status",
        "result",
        "code",
        "direction",
        "usage_source",
        "stage",
    }
)
_OTHER = "other"
_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
_SAMPLE_WINDOW = 10_000


def _lab(value: str | None, allowed: tuple[str, ...]) -> str:
    return value if value in allowed else _OTHER


# --- events ------------------------------------------------------------------


@dataclass(frozen=True)
class RequestEvent:
    request_id: str  # carried for traces and logs; never a metric label
    mode: str
    route: str
    cache_result: str
    outcome: str
    error_code: str | None
    escalated: bool
    accepted_small: bool
    stage_ms: Mapping[str, float]
    total_ms: float
    ttft_ms: float | None
    finished_at: float
    false_hit_audit: Literal["correct", "false_hit"] | None = None


@dataclass(frozen=True)
class AttemptEvent:
    mode: str
    role: str
    status: str
    duration_ms: float
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    usage_source: str


# --- metrics -----------------------------------------------------------------


@dataclass
class _ModeStats:
    requests: int = 0
    small_routed: int = 0
    accepted_small: int = 0
    escalated: int = 0
    cache_hits: int = 0
    audited: int = 0
    false_hits: int = 0
    errors: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    total_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_SAMPLE_WINDOW))
    ttft_ms: deque[float] = field(default_factory=lambda: deque(maxlen=_SAMPLE_WINDOW))
    stage_ms: dict[str, deque[float]] = field(
        default_factory=lambda: defaultdict(lambda: deque(maxlen=_SAMPLE_WINDOW))
    )
    first_finished: float | None = None
    last_finished: float | None = None


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self._lock = threading.Lock()
        self._by_mode: dict[str, _ModeStats] = defaultdict(_ModeStats)
        self._dropped = 0
        r = self.registry
        self._requests = Counter(
            "cognyx_requests", "Requests", ["mode", "route", "outcome"], registry=r
        )
        self._attempts = Counter(
            "cognyx_attempts", "Attempts", ["mode", "role", "status"], registry=r
        )
        self._cache = Counter(
            "cognyx_cache_lookups", "Cache lookups", ["mode", "result"], registry=r
        )
        self._audits = Counter(
            "cognyx_cache_false_hit_audits", "Audits", ["mode", "result"], registry=r
        )
        self._errors = Counter("cognyx_errors", "Typed errors", ["mode", "code"], registry=r)
        self._tokens = Counter("cognyx_tokens", "Tokens", ["mode", "direction"], registry=r)
        self._cost = Counter(
            "cognyx_provider_cost_usd", "Known provider cost", ["mode", "usage_source"], registry=r
        )
        self._cost_unknown = Counter(
            "cognyx_cost_unknown_attempts", "Attempts with unknown cost", ["mode"], registry=r
        )
        self._stage = Histogram(
            "cognyx_stage_duration_seconds",
            "Stage time",
            ["mode", "stage"],
            buckets=_BUCKETS,
            registry=r,
        )
        self._request_s = Histogram(
            "cognyx_request_duration_seconds", "End to end", ["mode"], buckets=_BUCKETS, registry=r
        )
        self._ttft = Histogram(
            "cognyx_ttft_seconds", "TTFT", ["mode"], buckets=_BUCKETS, registry=r
        )
        self._in_flight = Gauge("cognyx_in_flight", "In-flight provider calls", registry=r)
        self._queue = Gauge("cognyx_queue_depth", "Admission queue depth", registry=r)
        self._dropped_c = Counter(
            "cognyx_telemetry_dropped", "Dropped telemetry records", registry=r
        )

    # -- recording ------------------------------------------------------------

    def record_request(self, e: RequestEvent) -> None:
        mode = _lab(e.mode, MODES)
        route = _lab(e.route, ROUTES)
        outcome = _lab(e.outcome, OUTCOMES)
        with self._lock:
            s = self._by_mode[mode]
            s.requests += 1
            s.small_routed += route == "small"
            s.accepted_small += e.accepted_small
            s.escalated += e.escalated
            s.cache_hits += e.cache_result in ("hit_exact", "hit_semantic")
            if e.false_hit_audit is not None:
                s.audited += 1
                s.false_hits += e.false_hit_audit == "false_hit"
            if outcome == "error":
                s.errors[_lab(e.error_code, _ERROR_CODES)] += 1
            s.total_ms.append(e.total_ms)
            if e.ttft_ms is not None:
                s.ttft_ms.append(e.ttft_ms)
            for stage, ms in e.stage_ms.items():
                s.stage_ms[_lab(stage, STAGES)].append(ms)
            s.first_finished = (
                e.finished_at if s.first_finished is None else min(s.first_finished, e.finished_at)
            )
            s.last_finished = (
                e.finished_at if s.last_finished is None else max(s.last_finished, e.finished_at)
            )
        self._requests.labels(mode, route, outcome).inc()
        self._cache.labels(mode, _lab(e.cache_result, CACHE_RESULTS)).inc()
        if e.false_hit_audit is not None:
            self._audits.labels(mode, e.false_hit_audit).inc()
        if outcome == "error":
            self._errors.labels(mode, _lab(e.error_code, _ERROR_CODES)).inc()
        self._request_s.labels(mode).observe(e.total_ms / 1000)
        if e.ttft_ms is not None:
            self._ttft.labels(mode).observe(e.ttft_ms / 1000)
        for stage, ms in e.stage_ms.items():
            self._stage.labels(mode, _lab(stage, STAGES)).observe(ms / 1000)

    def record_attempt(self, a: AttemptEvent) -> None:
        mode = _lab(a.mode, MODES)
        self._attempts.labels(mode, _lab(a.role, _ROLES), _lab(a.status, _STATUSES)).inc()
        if a.input_tokens is not None:
            self._tokens.labels(mode, "input").inc(a.input_tokens)
        if a.output_tokens is not None:
            self._tokens.labels(mode, "output").inc(a.output_tokens)
        if a.cost_usd is None:
            self._cost_unknown.labels(mode).inc()  # counted, never added as zero
        else:
            self._cost.labels(mode, _lab(a.usage_source, _USAGE_SOURCES)).inc(a.cost_usd)

    def set_load(self, *, in_flight: int, queue_depth: int) -> None:
        self._in_flight.set(in_flight)
        self._queue.set(queue_depth)

    def count_dropped(self) -> None:
        with self._lock:
            self._dropped += 1
        self._dropped_c.inc()

    def exposition(self) -> bytes:
        return generate_latest(self.registry)

    # -- reading --------------------------------------------------------------

    def snapshot(self, mode: str | None = None) -> dict[str, object]:
        """One mode at a time. With several modes present, naming one is mandatory: pooling
        replay and live samples into one number would be a false measurement."""
        with self._lock:
            present = [m for m, s in self._by_mode.items() if s.requests]
            if mode is None:
                if len(present) > 1:
                    msg = f"several execution modes recorded {sorted(present)}: pass mode"
                    raise ValueError(msg)
                mode = present[0] if present else None
            s = self._by_mode.get(mode) if mode else None
            s = s or _ModeStats()
            window = (
                s.last_finished - s.first_finished
                if s.first_finished is not None and s.last_finished is not None
                else 0.0
            )
            return {
                "execution_mode": mode,
                "requests": s.requests,
                "errors_by_code": dict(s.errors),
                "accepted_rate": asdict(rate(s.accepted_small, s.small_routed)),
                "escalated_rate": asdict(rate(s.escalated, s.small_routed)),
                "cache_hit_rate": asdict(rate(s.cache_hits, s.requests)),
                "false_hit_audit_rate": asdict(rate(s.false_hits, s.audited)),
                "completion_latency_ms": asdict(quantile_summary(list(s.total_ms))),
                "ttft_ms": asdict(quantile_summary(list(s.ttft_ms))),
                "stage_ms": {k: asdict(quantile_summary(list(v))) for k, v in s.stage_ms.items()},
                "throughput_rps": s.requests / window if s.requests >= 2 and window > 0 else None,
                "telemetry_dropped": self._dropped,
                "notes": [STAGE_OVERLAP_NOTE],
            }


# --- bounded, non-blocking pipeline -------------------------------------------


class TelemetryPipeline:
    """`submit` is an O(1) non-blocking enqueue: a full queue drops the record and counts it,
    so analytics can never stall a provider call.

    NOT on the request path today. `Metrics` only touches in-memory counters under a lock, so
    `chat.py` records into it directly and no app starts a worker thread. This buffer exists
    for an exporter that does real I/O; wire it, and start its worker, when one is added.
    """

    def __init__(self, metrics: Metrics, *, maxsize: int = 10_000) -> None:
        self._metrics = metrics
        self._queue: queue.Queue[RequestEvent | AttemptEvent] = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.dropped = 0

    def submit(self, event: RequestEvent | AttemptEvent) -> bool:
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            self.dropped += 1
            self._metrics.count_dropped()
            return False
        return True

    def _handle(self, event: RequestEvent | AttemptEvent) -> None:
        if isinstance(event, RequestEvent):
            self._metrics.record_request(event)
        else:
            self._metrics.record_attempt(event)

    def drain(self) -> int:
        n = 0
        while True:
            try:
                event = self._queue.get_nowait()
            except queue.Empty:
                return n
            self._handle(event)
            n += 1

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="cognyx-telemetry", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                event = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            self._handle(event)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.drain()


# --- OpenTelemetry -----------------------------------------------------------


class Tracing:
    """A span per request, per stage and per attempt. Request IDs belong here, in traces."""

    def __init__(self, provider: TracerProvider | None = None) -> None:
        self._tracer = (provider or TracerProvider()).get_tracer("cognyx")

    @contextmanager
    def request_span(self, request_id: str, *, mode: str) -> Iterator[Span]:
        attrs = {"cognyx.request_id": request_id, "cognyx.execution_mode": mode}
        with self._tracer.start_as_current_span("cognyx.request", attributes=attrs) as span:
            yield span

    @contextmanager
    def stage_span(self, stage: str) -> Iterator[Span]:
        with self._tracer.start_as_current_span(f"cognyx.stage.{stage}") as span:
            yield span

    @contextmanager
    def attempt_span(self, role: str, *, model_id: str, mode: str) -> Iterator[Span]:
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model_id,
            "cognyx.attempt_role": role,
            "cognyx.execution_mode": mode,
            "cognyx.genai_semconv_version": GENAI_SEMCONV_VERSION,
        }
        with self._tracer.start_as_current_span(f"cognyx.attempt.{role}", attributes=attrs) as span:
            yield span

    @staticmethod
    def set_usage(span: Span, *, input_tokens: int | None, output_tokens: int | None) -> None:
        if input_tokens is not None:
            span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        if output_tokens is not None:
            span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
