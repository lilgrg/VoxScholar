"""Lightweight in-memory latency and counter registry for VoxScholar."""

from __future__ import annotations

from collections import defaultdict
from threading import Lock


class MetricsRegistry:
    """Thread-safe counter and duration recorder for health/perf reporting."""

    def __init__(self, max_samples_per_metric: int = 512) -> None:
        self._lock = Lock()
        self._max_samples = max_samples_per_metric
        self._counters: dict[str, int] = defaultdict(int)
        self._timings_ms: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, value: int = 1) -> None:
        """Increment a monotonic counter by ``value``."""
        with self._lock:
            self._counters[name] += value

    def observe_ms(self, name: str, duration_ms: float) -> None:
        """Record a duration sample in milliseconds, bounded to recent history."""
        with self._lock:
            samples = self._timings_ms[name]
            samples.append(max(0.0, float(duration_ms)))
            if len(samples) > self._max_samples:
                del samples[0]

    def summary(self) -> dict[str, object]:
        """Return a JSON-serializable snapshot of counters and p50/p95 timings."""
        with self._lock:
            timings: dict[str, dict[str, float]] = {}
            for key, samples in self._timings_ms.items():
                if not samples:
                    continue
                ordered = sorted(samples)
                p50 = ordered[int(0.50 * (len(ordered) - 1))]
                p95 = ordered[int(0.95 * (len(ordered) - 1))]
                timings[key] = {
                    "count": float(len(ordered)),
                    "p50_ms": round(p50, 2),
                    "p95_ms": round(p95, 2),
                    "max_ms": round(ordered[-1], 2),
                }
            return {"counters": dict(self._counters), "timings": timings}

    def reset(self) -> None:
        """Reset all counters and timing samples."""
        with self._lock:
            self._counters.clear()
            self._timings_ms.clear()


metrics_registry = MetricsRegistry()
