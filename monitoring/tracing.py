"""Request timelines and OpenTelemetry spans, including work shared by several callers."""

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

tracer = trace.get_tracer("inference_gateway")
propagator = TraceContextTextMapPropagator()
logger = logging.getLogger("gateway.request")
logger.propagate = False
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())

# An HTTP task owns one record. A batch worker borrows only the records in its current batch.
records: ContextVar[tuple[dict, ...]] = ContextVar("gateway_records", default=())


@contextmanager
def timed_span(name, **options):
    # The default exception event may contain payloads, credentials or a driver traceback.
    with tracer.start_as_current_span(
        "gateway." + name, record_exception=False, set_status_on_exception=False, **options
    ) as span:
        try:
            yield span
        except BaseException:
            span.set_status(trace.StatusCode.ERROR)
            raise


@contextmanager
def request_trace(request):
    state = request.state
    parents = request.headers.getlist("traceparent")
    carrier = {"traceparent": parents[0]} if len(parents) == 1 else {}
    parent = propagator.extract(carrier, context=Context())
    with timed_span("request", context=parent, kind=trace.SpanKind.SERVER) as span:
        context = span.get_span_context()
        state.trace_id = (
            trace.format_trace_id(context.trace_id)
            if context.is_valid
            else state.request_id.replace("-", "")
        )
        entry = dict(request_id=state.request_id, trace_id=state.trace_id, status=500, steps=[])
        token = records.set((entry,))
        started = perf_counter()
        try:
            yield entry
        finally:
            records.reset(token)
            entry["duration_ms"] = round((perf_counter() - started) * 1000, 3)
            entry["route"] = getattr(request.scope.get("route"), "name", "unmatched")
            if entry["status"] >= 400:
                default = {499: "disconnected", 500: "internal_error", 503: "unavailable"}
                entry["error"] = getattr(
                    state, "error_code", default.get(entry["status"], "http_error")
                )
            if entry["status"] >= 500:
                span.set_status(trace.StatusCode.ERROR)
            if hasattr(state, "cache_status"):
                entry["cache"] = state.cache_status
            span.set_attributes({k: v for k, v in entry.items() if k != "steps"})
            logger.info(json.dumps(dict(time=datetime.now(UTC).isoformat(), **entry)))


@contextmanager
def step(name, **fields):
    callers = records.get()
    with timed_span(name) as span:
        if callers:
            span.set_attribute("gateway.request_ids", tuple(c["request_id"] for c in callers))
        started = perf_counter()
        try:
            yield fields
        except BaseException:
            fields["failed"] = True
            raise
        finally:
            span.set_attributes(fields)
            duration = round((perf_counter() - started) * 1000, 3)
            for caller in callers:
                caller["steps"].append(dict(name=name, duration_ms=duration, **fields))


@dataclass(eq=False, slots=True)
class Submission:
    started: float = field(default_factory=perf_counter)
    callers: tuple = field(default_factory=records.get)
    span: trace.Span = field(default_factory=trace.get_current_span)


@contextmanager
def batch_trace(submissions: set[Submission]):
    # One submission can contribute several rows. Count its wait once per dispatch.
    callers, links = [], []
    now = perf_counter()
    batch_id = uuid4().hex
    for item in submissions:
        wait = round((now - item.started) * 1000, 3)
        item.span.add_event("gateway.queue", {"duration_ms": wait, "batch_id": batch_id})
        context = item.span.get_span_context()
        if context.is_valid:
            links.append(trace.Link(context))
        for caller in item.callers:
            caller["steps"].append(dict(name="queue", duration_ms=wait, batch_id=batch_id))
            callers.append(caller)
    token = records.set(tuple(callers))
    try:
        with timed_span("batch", context=Context(), links=links, attributes={"batch_id": batch_id}):
            yield
    finally:
        records.reset(token)
