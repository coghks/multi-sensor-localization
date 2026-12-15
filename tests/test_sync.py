import numpy as np

from locpy.sync import Synchronizer
from locpy.time_buffer import Status

MS = 1_000_000


def run(gnss_delay_ms, lag_ms=250, seconds=5):
    """IMU 400 Hz (0.3 ms latency), LiDAR 10 Hz ref=scan end arriving +25 ms,
    GNSS 1 Hz arriving +gnss_delay. Returns events and the synchronizer."""
    s = Synchronizer(lag_ms * MS, 1000 * MS, 20 * MS)
    arrivals = []
    for k in range(seconds * 400):
        t = int(k * 2.5 * MS)
        arrivals.append((t + int(0.3 * MS), "imu", t))
    for k in range(1, seconds * 10):
        t = k * 100 * MS
        arrivals.append((t + 25 * MS, "lidar", t))
    for k in range(1, seconds):
        t = k * 1000 * MS + 3 * MS
        arrivals.append((t + gnss_delay_ms * MS, "gnss", t))
    arrivals.sort()
    events = []
    for now, kind, t in arrivals:
        if kind == "imu":
            s.push_imu(t, np.array([1.0]))
        else:
            s.push(kind, t, t_arrival_ns=now)
        events += s.poll(now)
    return events, s


def test_in_order_no_drop_within_lag():
    ev, s = run(gnss_delay_ms=172)
    refs = [e.measurement.t_ref for e in ev]
    assert refs == sorted(refs)
    assert s.dropped == {}
    assert s.released["gnss"] == 4


def test_gnss_only_propagates_between_fixes():
    """1 Hz GNSS alone: IMU-only steps keep every window short (horizon is 1 s)."""
    s = Synchronizer(250 * MS, 1000 * MS, 20 * MS)
    ev = []
    for k in range(4000):
        t = int(k * 2.5 * MS)
        s.push_imu(t, np.zeros(1))
        if k % 400 == 1:
            s.push("gnss", t)
        ev += s.poll(t)
    assert all(e.status is Status.OK for e in ev)
    assert s.released["gnss"] == 10 and s.released["propagate"] > 50
    assert max(e.measurement.t_ref - e.t_prev for e in ev) <= 101 * MS


def test_windows_chain_and_integrate():
    ev, _ = run(gnss_delay_ms=100)
    for a, b in zip(ev, ev[1:]):
        assert b.t_prev == a.measurement.t_ref
        assert b.status is Status.OK
        assert b.imu[0][0] == b.t_prev and b.imu[-1][0] == b.measurement.t_ref
    # integral of a constant 1 over all windows = elapsed time
    total = sum(sum((t1 - t0) for (t0, _), (t1, _) in zip(e.imu, e.imu[1:])) for e in ev[1:])
    assert total == ev[-1].measurement.t_ref - ev[0].measurement.t_ref


def test_late_beyond_lag_dropped():
    _, s = run(gnss_delay_ms=400)
    assert s.dropped.get("gnss", 0) == 4


def test_waits_for_imu():
    s = Synchronizer(250 * MS, 1000 * MS, 20 * MS)
    s.push_imu(0, np.zeros(1))
    s.push("gnss", 0)
    s.push("gnss", 100 * MS)
    assert len(s.poll(1000 * MS)) == 1     # second one: IMU has not reached 100 ms
    assert s.pending == 1
    s.push_imu(100 * MS, np.zeros(1))
    ev = s.poll(1000 * MS)
    assert len(ev) == 1 and ev[0].status is Status.GAP   # 100 ms hole > 20 ms


def test_predict_window_reaches_newest_imu():
    ev, s = run(gnss_delay_ms=100)
    st, w = s.predict_window()
    assert st is Status.OK
    assert w[0][0] == s.t_filter and w[-1][0] == s.imu.newest
    assert s.imu.newest - s.t_filter >= 250 * MS - 3 * MS
