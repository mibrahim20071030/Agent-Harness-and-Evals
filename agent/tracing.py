"""Sends a record of each run to Langfuse, for reading what happened. A tracing failure never changes a run.

Client behaviour follows the installed langfuse 5.3.0 source (_client/client.py), checked 2026-12-12.
"""

import logging
import os
from contextlib import contextmanager

from langfuse import Langfuse
from langfuse.span_filter import is_langfuse_span

log = logging.getLogger(__name__)

SETTINGS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")


class Tracer:
    """Wraps a Langfuse client so that none of its errors reach the caller. Without a client it does nothing."""

    def __init__(self, client=None):
        self._client = client

    @contextmanager
    def observe(self, name: str, as_type: str = "span", **fields):
        """Record the block as one observation and yield it, or None. One opened inside another becomes its child."""
        manager = observation = None
        if self._client:
            try:
                manager = self._client.start_as_current_observation(name=name, as_type=as_type, **fields)
                observation = manager.__enter__()
            except Exception as error:  # noqa: BLE001
                manager = None
                _warn("start an observation", error)
        try:
            yield observation
        except BaseException as error:  # the caller's own error: note it and pass it on
            self.update(observation, level="ERROR", status_message=f"{type(error).__name__}: {error}")
            raise
        finally:
            if manager:
                try:
                    # Not told about the caller's error: it would send the traceback, with every error chained to it.
                    manager.__exit__(None, None, None)
                except Exception as error:  # noqa: BLE001
                    _warn("end an observation", error)

    def update(self, observation, **fields) -> None:
        if observation is None:
            return
        try:
            observation.update(**fields)
        except Exception as error:  # noqa: BLE001
            _warn("update an observation", error)

    def trace_id(self, observation) -> str:
        """The ID of the trace the observation belongs to, or "" if there is none."""
        if observation is None:
            return ""
        try:
            trace_id = observation.trace_id
            return trace_id if trace_id.strip("0") else ""  # all zeros: the observation is not being recorded
        except Exception as error:  # noqa: BLE001
            _warn("read the trace ID", error)
            return ""

    def score(self, trace_id: str, name: str, value: bool | float | str, comment: str | None = None) -> None:
        """Attach one check result to a finished trace."""
        if not self._client or not trace_id:
            return
        # bool comes first: in Python a bool is also a number.
        data_type = "BOOLEAN" if isinstance(value, bool) else "CATEGORICAL" if isinstance(value, str) else "NUMERIC"
        try:
            self._client.create_score(trace_id=trace_id, name=name, value=value, data_type=data_type, comment=comment)
        except Exception as error:  # noqa: BLE001
            _warn("save a score", error)

    def flush(self) -> None:
        """Send everything still in memory. A script must call this before it ends."""
        if not self._client:
            return
        try:
            self._client.flush()
        except Exception as error:  # noqa: BLE001
            _warn("flush", error)


def _warn(action: str, error: Exception) -> None:
    """Only the error's type: its text could hold request details."""
    log.warning("Tracing could not %s: %s", action, type(error).__name__)


def make_tracer(enabled: bool, span_exporter=None) -> Tracer:
    """A tracer for this process. Missing settings raise here, before any run: Langfuse alone would silently send nothing.

    span_exporter replaces the network in tests.
    """
    if not enabled:
        return Tracer(None)
    missing = [name for name in SETTINGS if not os.environ.get(name)]
    if missing:
        raise ValueError(f"Tracing needs these settings in .env: {', '.join(missing)}")
    for name, off in (("LANGFUSE_TRACING_ENABLED", "false"), ("OTEL_SDK_DISABLED", "true")):
        if os.environ.get(name, "").lower() == off:
            raise ValueError(f"{name}={off} turns tracing off. Remove it, or run without tracing")
    # Only our own observations: the in-process MCP server makes spans too, which would repeat each search
    # and could hold the text of a server crash.
    return Tracer(Langfuse(should_export_span=is_langfuse_span, span_exporter=span_exporter))
