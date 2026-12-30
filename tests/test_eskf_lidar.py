"""Relative-pose (LiDAR odometry) updates with stochastic cloning, weeks 9-12 S5."""
import numpy as np
import pytest

from locpy import eskf, offline, so3
from test_eskf_jacobians import random_case
from test_eskf_offline import converted_inputs

DEG = np.pi / 180


def lidar(inp, seed=0, sp=0.02, sth=0.05, yaw_drift=0.0, pos_step=None):
    """LiDAR odometry at 10 Hz: true motion, random-walk noise per 1 s interval, own world frame."""
    rng = np.random.default_rng(seed)
    t = inp.gt_t
    n = len(t)
    R0 = offline.rot_z(1.0)
    p, R = [np.zeros(3)], [R0]
    k = 1 / np.sqrt(np.round(1.0 / np.median(np.diff(t))))
    for i in range(1, n):
        dp = inp.gt_R[i - 1].T @ (inp.gt_p[i] - inp.gt_p[i - 1]) + rng.normal(0, sp * k, 3)
        dR = inp.gt_R[i - 1].T @ inp.gt_R[i] @ so3.exp(rng.normal(0, sth * DEG * k, 3) + [0, 0, yaw_drift * DEG])
        if pos_step is not None and i == pos_step:
            dp = dp + [3.0, 0, 0]
        p.append(p[-1] + R[-1] @ dp)
        R.append(R[-1] @ dR)
    return offline.LidarOdom(t.copy(), np.array(p), np.array(R), np.ones(n, bool))


def cloned_filter(seed=3):
    x, *_ = random_case(seed)
    A = np.random.default_rng(seed).normal(size=(15, 15)) * 0.1
    f = eskf.ESKF(x, A @ A.T + 1e-3 * np.eye(15))
    f.clone_pose()
    for _ in range(20):
        f.predict([0.1, 0.0, 0.4], [1.0, 0.5, 9.8], [0.1, 0.0, 0.4], [1.0, 0.5, 9.8], 0.02)
    return f


def test_H_matches_finite_difference():
    f = cloned_filter()
    dp0, dR0, H = f.relative_pose_model()
    pc, Rc = f.clone
    eps, Hn = 1e-6, np.zeros((6, 21))
    for j in range(21):
        out = []
        for s in (eps, -eps):
            d = np.zeros(21); d[j] = s
            x = eskf.inject(f.x, d[:15])
            p1, R1 = pc + d[15:18], Rc @ so3.exp(d[18:21])
            out.append(np.r_[R1.T @ (x.p - p1), so3.log(dR0.T @ R1.T @ x.R)])
        Hn[:, j] = (out[0] - out[1]) / (2 * eps)
    assert np.allclose(H, Hn, atol=1e-7)


def test_other_updates_unchanged_by_a_clone_and_correct_it():
    a, b = cloned_filter(), cloned_filter()
    b.clone = None
    for f in (a, b):
        f.update_gnss(f.x.p + [1.0, -2.0, 0.5], 4.0)
        f.update_nhc(0.2)
    assert np.allclose(a.x.p, b.x.p) and np.allclose(a.P, b.P)
    assert not np.allclose(a.clone[0], cloned_filter().clone[0])


def test_inflated_position_leaves_relative_motion_known():
    f = cloned_filter()
    _, _, H = f.relative_pose_model()
    S = lambda: H @ np.block([[f.P, f.Pxc], [f.Pxc.T, f.Pcc]]) @ H.T              # noqa: E731
    before = S()
    f.inflate_position([1600.0, 900.0, 25.0])
    assert np.allclose(before, S(), atol=1e-8)


@pytest.mark.parametrize("kind", ["straight", "circle"])
def test_outage_drift(kind):
    """45 s without GNSS: the IMU alone drifts by metres, with LiDAR by the LiDAR drift."""
    inp = converted_inputs(kind, T=90.0, seed=2)
    base = dict(sigma_v_min=2.0, noise=eskf.NoiseParams(), outage=(40, 85))
    e0 = offline.evaluate(inp, offline.run(inp, offline.Options(**base)), (60, 85))
    r = offline.run(inp, offline.Options(**base), lidar(inp))
    e1 = offline.evaluate(inp, r, (60, 85))
    assert e1["h"][2] < 0.2 * e0["h"][2], (e0["h"], e1["h"])
    assert r["lo_used"].mean() > 0.97
    assert 4.0 < r["lo_nis"].mean() < 8.0                          # 6 when consistent


def test_consistent_over_seeds():
    """Horizontal NEES (expected 2) and yaw NEES (expected 1) at the end of an outage, 12 runs."""
    h, y = [], []
    for s in range(12):
        inp = converted_inputs("circle", T=60.0, seed=s)
        o = offline.Options(sigma_v_min=2.0, noise=eskf.NoiseParams(), outage=(30, 60))
        e = offline.evaluate(inp, offline.run(inp, o, lidar(inp, seed=100 + s, sp=0.02, sth=0.05)), (50, 60))
        h.append(e["nees_h"].mean()); y.append(e["nees_yaw"].mean())
    assert 0.8 < np.mean(h) < 4.0, h
    assert 0.3 < np.mean(y) < 2.5, y


def test_wrong_step_is_gated():
    inp = converted_inputs("straight", T=60.0, seed=1)
    o = offline.Options(sigma_v_min=2.0, noise=eskf.NoiseParams())
    r = offline.run(inp, o, lidar(inp, pos_step=300))
    assert (~r["lo_used"]).sum() == 1
    assert offline.evaluate(inp, r)["h"][2] < 4.0
