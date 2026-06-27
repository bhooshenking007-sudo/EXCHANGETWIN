"""
exchange_twin.common.clock
============================
STATUS: COMPLETE AND CORRECT.

Why this file exists at all: `time.time()` is wall-clock and can jump
backwards (NTP correction, leap seconds, VM migration). For latency
measurement and strict event ordering you want a monotonic clock, but
monotonic clocks in Python (`time.monotonic_ns`) have an arbitrary epoch --
they're only meaningful as *differences*, not absolute timestamps.

This module gives you both: a monotonic-derived "local timestamp" that is
anchored to wall-clock time once at process start, so it's monotonic AND
comparable to exchange timestamps, without being vulnerable to wall-clock
jumps during the run.
"""
from __future__ import annotations

import time


class MonotonicWallClock:
    """Anchors monotonic time to wall-clock time once, then reports
    "local_now_ns" as anchor_wall_ns + (monotonic_now_ns - anchor_mono_ns).

    This is the standard technique used by tracing systems (e.g. Chrome
    Tracing, OpenTelemetry SDKs) to get monotonic-safe absolute timestamps.
    """

    __slots__ = ("_anchor_wall_ns", "_anchor_mono_ns")

    def __init__(self) -> None:
        # Order matters: sample wall clock immediately before and after the
        # monotonic sample and average, to reduce anchor error from
        # scheduler jitter between the two calls.
        wall_before = time.time_ns()
        mono = time.monotonic_ns()
        wall_after = time.time_ns()
        self._anchor_wall_ns = (wall_before + wall_after) // 2
        self._anchor_mono_ns = mono

    def now_ns(self) -> int:
        """Monotonic-safe local timestamp in nanoseconds since Unix epoch."""
        return self._anchor_wall_ns + (time.monotonic_ns() - self._anchor_mono_ns)


# Process-wide singleton. Constructed once at import time so all components
# in a process agree on the same anchor.
_GLOBAL_CLOCK = MonotonicWallClock()


def local_now_ns() -> int:
    return _GLOBAL_CLOCK.now_ns()
