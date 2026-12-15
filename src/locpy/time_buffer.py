"""Time-indexed sample buffer (e.g. IMU history) with interpolation.

Design from the 2026-12-15 timing measurements (scripts/tools/stamp_stats.py):
  * stamps per topic never go backwards in either UrbanNav bag -> append-only;
    an out-of-order push is rejected and counted, not inserted.
  * IMU stamps jitter (local std 0.3 ms @100 Hz, ~1 ms @400 Hz) but do not drift away
    from the grid -> stamps are used as-is (no re-gridding); dt errors come in
    compensating pairs and do not accumulate.
  * real gaps exist (MU1: up to 10.2 ms = 4 samples) -> interpolation across a gap is
    allowed up to max_gap; longer gaps return Status.GAP so the caller can decide.
  * the slowest input (GNSS, ~170 ms max latency) defines the horizon: the history
    must reach back at least that far (plus LiDAR scan length) when it arrives.
Times are int nanoseconds (same as ROS stamps) to avoid float rounding at 1e18.
"""
from __future__ import annotations

import bisect
from enum import Enum
from typing import Any, Callable

import numpy as np


class Status(Enum):
    OK = "ok"
    TOO_OLD = "too_old"      # before the oldest sample kept (pruned or never seen)
    NOT_YET = "not_yet"      # after the newest sample: wait for more data
    GAP = "gap"              # bracketing samples further apart than max_gap


def lerp(a, b, w: float):
    return (1.0 - w) * np.asarray(a, float) + w * np.asarray(b, float)


def slerp(q0, q1, w: float) -> np.ndarray:
    """Quaternion (x, y, z, w) slerp along the shorter arc."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = lerp(q0, q1, w)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - w) * th) * q0 + np.sin(w * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


class TimeBuffer:
    def __init__(self, horizon_ns: int, max_gap_ns: int,
                 interp: Callable[[Any, Any, float], Any] = lerp) -> None:
        self.horizon_ns = int(horizon_ns)
        self.max_gap_ns = int(max_gap_ns)
        self.interp = interp
        self._t: list[int] = []
        self._v: list[Any] = []
        self.rejected = 0     # out-of-order or duplicate pushes

    def __len__(self) -> int:
        return len(self._t)

    @property
    def oldest(self) -> int | None:
        return self._t[0] if self._t else None

    @property
    def newest(self) -> int | None:
        return self._t[-1] if self._t else None

    def push(self, t_ns: int, value) -> bool:
        t_ns = int(t_ns)
        if self._t and t_ns <= self._t[-1]:
            self.rejected += 1
            return False
        self._t.append(t_ns)
        self._v.append(value)
        self._prune()
        return True

    def _prune(self) -> None:
        cut = self._t[-1] - self.horizon_ns
        # keep the last sample at/before the cut so a query at the horizon can interpolate
        i = max(0, bisect.bisect_right(self._t, cut) - 1)
        if i:
            del self._t[:i], self._v[:i]

    def _bracket(self, t: int) -> tuple[Status, int]:
        if not self._t or t > self._t[-1]:
            return Status.NOT_YET, -1
        if t < self._t[0]:
            return Status.TOO_OLD, -1
        i = bisect.bisect_left(self._t, t)          # _t[i] >= t
        if self._t[i] == t:
            return Status.OK, i
        if self._t[i] - self._t[i - 1] > self.max_gap_ns:
            return Status.GAP, i
        return Status.OK, i

    def query(self, t_ns: int):
        """(status, value at t). Value is interpolated between the bracketing samples."""
        t = int(t_ns)
        st, i = self._bracket(t)
        if st is not Status.OK:
            return st, None
        if self._t[i] == t:
            return st, self._v[i]
        t0, t1 = self._t[i - 1], self._t[i]
        return st, self.interp(self._v[i - 1], self._v[i], (t - t0) / (t1 - t0))

    def window(self, t0_ns: int, t1_ns: int):
        """(status, [(t, value), ...]) covering [t0, t1] exactly: interpolated endpoints
        plus every stored sample strictly inside. This is what IMU propagation from one
        measurement time to the next consumes."""
        t0, t1 = int(t0_ns), int(t1_ns)
        if t1 < t0:
            raise ValueError("t1 < t0")
        out = []
        for t in (t0, t1):
            st, _ = self._bracket(t)
            if st is not Status.OK:
                return st, None
        _, v0 = self.query(t0)
        _, v1 = self.query(t1)
        out.append((t0, v0))
        a = bisect.bisect_right(self._t, t0)
        b = bisect.bisect_left(self._t, t1)
        for j in range(a, b):
            if self._t[j] - (out[-1][0]) > self.max_gap_ns:
                return Status.GAP, None
            out.append((self._t[j], self._v[j]))
        if t1 > t0:
            if t1 - out[-1][0] > self.max_gap_ns:
                return Status.GAP, None
            out.append((t1, v1))
        return Status.OK, out
