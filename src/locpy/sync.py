"""Fixed-lag synchronizer: hands measurements to the estimator in stamp order.

Policy (decided 2026-12-15 from buffer_replay.py): the filter runs at
    watermark = now - lag
where now is the arrival clock (host time; bag time in replay). A measurement whose
reference time is <= watermark and whose IMU coverage exists is released; everything
released is in non-decreasing reference-time order, so the estimator never sees an
out-of-sequence measurement. A measurement arriving with ref < last released time is
dropped and counted (late beyond the lag). Measured need: lag >= 172 ms (20190428 GNSS),
chosen lag 250 ms.

The estimator propagates through `event.imu` (the IMU window from the previous event
time to this measurement time, interpolated endpoints) and then updates. Low-latency
output = estimator state propagated with `predict_window()` from the last event time to
the newest IMU sample.

Reference times: GNSS stamp; LiDAR scan END (the scan is deskewed to its end), i.e.
stamp for lidar_stamp=end, stamp + period for lidar_stamp=start.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any

from .time_buffer import Status, TimeBuffer


@dataclass(order=True)
class Measurement:
    t_ref: int
    seq: int
    kind: str = field(compare=False)
    payload: Any = field(compare=False, default=None)
    t_arrival: int = field(compare=False, default=0)


@dataclass
class Event:
    t_prev: int                 # estimator time before this event
    measurement: Measurement    # kind "propagate" = IMU-only step to the watermark
    status: Status              # status of the IMU window [t_prev, t_ref]
    imu: list | None            # [(t, sample), ...] or None if status is not OK


class Synchronizer:
    def __init__(self, lag_ns: int, imu_horizon_ns: int, imu_max_gap_ns: int,
                 propagate_step_ns: int = 100_000_000) -> None:
        if imu_horizon_ns <= lag_ns + propagate_step_ns:
            raise ValueError("IMU horizon must exceed lag + propagate_step (window back to t_prev)")
        self.lag_ns = int(lag_ns)
        self.propagate_step_ns = int(propagate_step_ns)
        self.imu = TimeBuffer(imu_horizon_ns, imu_max_gap_ns)
        self._q: list[Measurement] = []
        self._seq = itertools.count()
        self.t_filter: int | None = None   # time of the last released event
        self.dropped: dict[str, int] = {}
        self.released: dict[str, int] = {}

    def push_imu(self, t_ns: int, sample) -> bool:
        return self.imu.push(t_ns, sample)

    def push(self, kind: str, t_ref_ns: int, payload=None, t_arrival_ns: int = 0) -> bool:
        t_ref = int(t_ref_ns)
        if self.t_filter is not None and t_ref < self.t_filter:
            self.dropped[kind] = self.dropped.get(kind, 0) + 1
            return False
        heapq.heappush(self._q, Measurement(t_ref, next(self._seq), kind, payload, int(t_arrival_ns)))
        return True

    def poll(self, now_ns: int) -> list[Event]:
        """Release every queued measurement with t_ref <= now - lag that the IMU covers."""
        out: list[Event] = []
        watermark = int(now_ns) - self.lag_ns
        while self._q and self._q[0].t_ref <= watermark:
            m = self._q[0]
            if self.imu.newest is None or self.imu.newest < m.t_ref:
                return out                 # IMU late (outage): wait, keep order
            heapq.heappop(self._q)
            out.append(self._release(m))
        # No measurement up to the watermark: advance with an IMU-only step so the
        # estimator never needs IMU older than lag + step (MU1: 131 s GNSS outage).
        if (self.t_filter is not None and self.imu.newest is not None
                and min(watermark, self.imu.newest) - self.t_filter >= self.propagate_step_ns):
            t = min(watermark, self.imu.newest)
            out.append(self._release(Measurement(t, next(self._seq), "propagate")))
        return out

    def _release(self, m: Measurement) -> Event:
        if self.t_filter is None:          # first measurement initializes the time
            ev = Event(m.t_ref, m, Status.OK, [])
        else:
            st, w = self.imu.window(self.t_filter, m.t_ref)
            ev = Event(self.t_filter, m, st, w)
        self.t_filter = m.t_ref
        self.released[m.kind] = self.released.get(m.kind, 0) + 1
        return ev

    def predict_window(self):
        """IMU window from the estimator time to the newest IMU sample (forward prediction)."""
        if self.t_filter is None or self.imu.newest is None:
            return Status.NOT_YET, None
        return self.imu.window(self.t_filter, max(self.t_filter, self.imu.newest))

    @property
    def pending(self) -> int:
        return len(self._q)
