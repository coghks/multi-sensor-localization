import numpy as np
import pytest

from locpy.time_buffer import Status, TimeBuffer, slerp

MS = 1_000_000


def imu_like(n=100, T=10 * MS, horizon=500 * MS, gap=35 * MS):
    b = TimeBuffer(horizon, gap)
    for k in range(n):
        b.push(k * T, np.array([k, 2.0 * k]))
    return b


def test_query_interpolates_and_reports_edges():
    b = imu_like()
    st, v = b.query(505 * MS)               # between k=50 and 51
    assert st is Status.OK
    np.testing.assert_allclose(v, [50.5, 101.0])
    assert b.query(990 * MS)[0] is Status.OK     # newest sample exactly
    assert b.query(991 * MS)[0] is Status.NOT_YET
    assert b.query(0)[0] is Status.TOO_OLD       # pruned: horizon 500 ms


def test_prune_keeps_horizon():
    b = imu_like()
    assert b.newest - b.oldest >= b.horizon_ns
    assert b.newest - b.oldest < b.horizon_ns + 10 * MS
    assert b.query(b.newest - b.horizon_ns)[0] is Status.OK


def test_out_of_order_rejected():
    b = imu_like(n=5)
    assert not b.push(20 * MS, np.zeros(2))
    assert not b.push(40 * MS, np.zeros(2))  # duplicate of newest
    assert b.rejected == 2 and len(b) == 5


def test_gap():
    b = TimeBuffer(10**9, 15 * MS)
    for t in (0, 10, 20, 60, 70):           # 40 ms hole
        b.push(t * MS, np.array([float(t)]))
    assert b.query(15 * MS)[0] is Status.OK
    assert b.query(40 * MS)[0] is Status.GAP
    assert b.window(0, 20 * MS)[0] is Status.OK
    assert b.window(0, 70 * MS)[0] is Status.GAP


def test_window_endpoints_and_inner_samples():
    b = imu_like()
    st, w = b.window(603 * MS, 637 * MS)
    assert st is Status.OK
    ts = [t for t, _ in w]
    assert ts == [603 * MS, 610 * MS, 620 * MS, 630 * MS, 637 * MS]
    np.testing.assert_allclose(w[0][1], [60.3, 120.6])
    np.testing.assert_allclose(w[-1][1], [63.7, 127.4])
    # integral of a linear signal with trapezoids over the window is exact
    t = np.array(ts) / 1e9
    x = np.array([v[0] for _, v in w])
    assert float(np.sum((x[1:] + x[:-1]) / 2 * np.diff(t))) == pytest.approx((63.7 ** 2 - 60.3 ** 2) / 2 / 100)
    st, w = b.window(610 * MS, 610 * MS)
    assert st is Status.OK and len(w) == 1


def test_jittered_stamps_still_monotone():
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.normal(2.5, 0.25, 4000).clip(0.3)) * MS
    b = TimeBuffer(10**9, 12 * MS)
    assert all(b.push(int(x), np.zeros(3)) for x in t)
    assert b.rejected == 0


def test_slerp():
    def qz(deg):
        h = np.radians(deg) / 2
        return np.array([0, 0, np.sin(h), np.cos(h)])
    np.testing.assert_allclose(slerp(qz(10), qz(50), 0.25), qz(20), atol=1e-12)
    np.testing.assert_allclose(slerp(qz(10), -qz(50), 0.5), qz(30), atol=1e-12)  # sign flip
    b = TimeBuffer(10**9, 10**9, interp=slerp)
    b.push(0, qz(0))
    b.push(100, qz(90))
    np.testing.assert_allclose(b.query(50)[1], qz(45), atol=1e-12)
