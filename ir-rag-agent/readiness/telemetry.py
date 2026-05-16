"""
OpenTelemetry setup for readiness runs.

Each RAG node emits an independent span. Span attributes are dumped as JSON
paper artifacts and also feed the readiness metrics collector.
"""
import time
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


_memory_exporter = InMemorySpanExporter()
_provider_ready = False
_service_name = "ir_rag_agent"


def setup_tracer(service_name: str = "ir_rag_agent", verbose: bool = False):
    """Initialize the global tracer once and return a tracer."""
    global _provider_ready, _service_name
    _service_name = service_name
    if not _provider_ready:
        provider = TracerProvider(
            resource=Resource.create({"service.name": service_name})
        )
        provider.add_span_processor(SimpleSpanProcessor(_memory_exporter))
        if verbose:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _provider_ready = True
    return trace.get_tracer(service_name)


def get_tracer():
    return trace.get_tracer(_service_name)


def reset_spans() -> None:
    _memory_exporter.clear()


def get_finished_spans() -> list:
    return list(_memory_exporter.get_finished_spans())


def spans_to_dict(spans) -> list:
    out = []
    for span_obj in spans:
        out.append(
            {
                "name": span_obj.name,
                "trace_id": format(span_obj.context.trace_id, "032x"),
                "span_id": format(span_obj.context.span_id, "016x"),
                "parent_id": (
                    format(span_obj.parent.span_id, "016x") if span_obj.parent else None
                ),
                "start_ns": span_obj.start_time,
                "end_ns": span_obj.end_time,
                "duration_ms": (span_obj.end_time - span_obj.start_time) / 1e6,
                "status": span_obj.status.status_code.name,
                "attributes": dict(span_obj.attributes) if span_obj.attributes else {},
                "events": [
                    {"name": event.name, "attributes": dict(event.attributes or {})}
                    for event in span_obj.events
                ],
            }
        )
    return out


@contextmanager
def span(name: str, **attributes):
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span_obj:
        for key, value in attributes.items():
            span_obj.set_attribute(key, value)
        start = time.perf_counter()
        try:
            yield span_obj
        finally:
            span_obj.set_attribute("latency_ms", (time.perf_counter() - start) * 1000)
