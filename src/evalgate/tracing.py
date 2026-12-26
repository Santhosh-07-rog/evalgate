"""OpenTelemetry-compatible JSONL trace span recorder (zero SDK dependency)."""

from __future__ import annotations

import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TraceSpan(BaseModel):
    """OTel-shaped timing span exportable to JSONL for observability pipelines."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    duration_ms: float
    status_code: str = "OK"
    attributes: dict[str, Any] = Field(default_factory=dict)


class SpanRecorder:
    """Collects hierarchical timing spans across retrieval, rerank, generate, and score."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or secrets.token_hex(16)
        self._spans: list[TraceSpan] = []
        self._active_stack: list[str] = []

    @property
    def spans(self) -> list[TraceSpan]:
        return list(self._spans)

    @contextmanager
    def span(
        self,
        name: str,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Record a timed span; nests automatically under the currently active span."""
        span_id = secrets.token_hex(8)
        effective_parent = (
            parent_span_id
            if parent_span_id is not None
            else (self._active_stack[-1] if self._active_stack else None)
        )
        attrs: dict[str, Any] = dict(attributes or {})
        start_ns = time.time_ns()
        start_perf = time.perf_counter_ns()
        status = "OK"
        self._active_stack.append(span_id)
        try:
            yield attrs
        except Exception as exc:
            status = "ERROR"
            attrs["error.type"] = type(exc).__name__
            attrs["error.message"] = str(exc)
            raise
        finally:
            self._active_stack.pop()
            elapsed_ns = time.perf_counter_ns() - start_perf
            end_ns = start_ns + elapsed_ns
            self._spans.append(
                TraceSpan(
                    trace_id=self.trace_id,
                    span_id=span_id,
                    parent_span_id=effective_parent,
                    name=name,
                    start_time_unix_nano=start_ns,
                    end_time_unix_nano=end_ns,
                    duration_ms=round(elapsed_ns / 1_000_000.0, 4),
                    status_code=status,
                    attributes=attrs,
                )
            )

    def current_parent_hint(self) -> str | None:
        return self._spans[-1].span_id if self._spans else None

    def write_jsonl(self, path: str | Path) -> Path:
        """Persist collected spans as newline-delimited JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [item.model_dump_json() for item in self._spans]
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out
