"""Weeks 9-10 S3: scan-to-local-map odometry and its evaluation."""
import numpy as np
import pytest

from locpy import so3
from locpy.lidar import cloud, evaluate, icp, odometry, synth

DEG = np.pi / 180


@pytest.fixture(scope="module")
def arc():
    """Static scans on a 20 m radius arc, 0.5 m and 1.4 deg apart."""
    sc, w = synth.plaza(), 0.25
    poses = [(synth.rz(w * 0.1 * k + np.pi / 2),
              np.array([20 * np.cos(w * 0.1 * k), 20 * np.sin(w * 0.1 * k), 2.0])) for k in range(60)]
    return poses, [synth.scan(sc, synth.static_pose(*p), seed=k) for k, p in enumerate(poses)]


def run(poses, scans, **kw):
    lo = odometry.LidarOdometry(odometry.OdomOptions(init="cv", deskew=False, **kw), *poses[0])
    steps = [lo.step(s.xyz, np.array([0.1 * k])) for k, s in enumerate(scans)]
    dp, _ = icp.pose_error(steps[-1].R, steps[-1].p, *poses[-1])
    return np.linalg.norm(dp), steps


def test_local_map_beats_scan_to_scan(arc):
    e_map, steps = run(*arc)
    e_s2s, _ = run(*arc, kf_dist=0.0, kf_max=1)
    assert not any(s.fallback for s in steps)
    assert e_map < 0.03                                   # 29.5 m of path
    assert e_map < 0.5 * e_s2s


def test_garbage_scan_falls_back_to_prior_and_stays_out_of_the_map(arc):
    poses, scans = arc
    lo = odometry.LidarOdometry(odometry.OdomOptions(init="cv", deskew=False), *poses[0])
    for k in range(10):
        lo.step(scans[k].xyz, np.array([0.1 * k]))
    n_kf, before = len(lo.kfs), lo.map
    junk = np.random.default_rng(0).uniform(-3, 3, (200, 3)) + [0, 0, 30]
    s = lo.step(junk, np.array([1.0]))
    assert s.fallback and not s.keyframe
    assert len(lo.kfs) == n_kf and lo.map is before
    assert np.linalg.norm(icp.pose_error(s.R, s.p, *poses[10])[0]) < 0.05    # prior: constant velocity


# ---------------------------------------------------------------- evaluation helpers

def curve(T=120.0, dt=0.1, v=8.0):
    """Straight pieces and turns, level ground."""
    t = np.arange(0, T, dt)
    wz = np.where((t % 40) > 30, 0.3 * np.sin((t % 40 - 30) / 10 * np.pi), 0.0)
    psi = np.cumsum(wz) * dt
    p = np.cumsum(np.c_[np.cos(psi), np.sin(psi), 0 * psi] * v * dt, axis=0)
    return t, p, np.array([synth.rz(a) for a in psi]), wz


def test_rpe_and_alignment():
    t, p, R, _ = curve()
    G, d = so3.exp([0.0, 0.0, 0.7]), np.array([30.0, -5, 2])
    dist = evaluate.path_length(p)
    seg = evaluate.rpe(p, R, p @ G.T + d, G @ R, dist, 100.0)      # a global transform is no drift
    assert len(seg["i"]) > 50 and max(seg["h"].max(), seg["v"].max(), seg["rot"].max()) < 1e-6
    np.testing.assert_allclose(evaluate.align(p @ G.T + d, p), p, atol=1e-9)
    seg = evaluate.rpe(p, R, 1.02 * p, R, dist, 100.0)             # 2 % scale error
    assert np.median(seg["h"]) == pytest.approx(2.0, abs=0.1)


def test_mounting_yaw_shows_sideways():
    t, p, R, _ = curve()
    X = synth.rz(2 * DEG)                                 # LiDAR frame turned 2 deg in the vehicle
    st = evaluate.straight_steps(t[::10], p[::10], R[::10], p[::10], (R @ X)[::10])
    d = np.median(st["lo"] - st["gt"], axis=0)
    assert d[1] == pytest.approx(-8.0 * np.sin(2 * DEG), abs=0.02)
    assert abs(d[0]) < 0.01


@pytest.mark.parametrize("off", [0.0, 0.0144, -0.03])
def test_time_offset(off):
    t, _, _, _ = curve()
    tg = np.arange(-1, 121, 0.01)
    rate = lambda x: np.where((x % 40) > 30, 0.3 * np.sin((x % 40 - 30) / 10 * np.pi), 0.0)   # noqa: E731
    yaw = np.r_[0, np.cumsum(0.5 * (rate(tg[1:]) + rate(tg[:-1])) * np.diff(tg))]
    R = np.array([synth.rz(a) for a in np.interp(t + off, tg, yaw)])    # LiDAR stamps early by off
    d, _, _ = evaluate.time_offset(t, R, tg, rate(tg) + 0.003)          # + gyro bias
    assert d == pytest.approx(off, abs=5e-4)


def test_mount_rotation_removed_from_rpe():
    t, p, R, _ = curve()
    X = so3.exp([0, 1 * DEG, 0]) @ synth.rz(2 * DEG)
    lo_R = R @ X
    raw = evaluate.rpe(p, R, p, lo_R, evaluate.path_length(p), 100.0)
    fit = evaluate.mount_rotation(evaluate.straight_steps(t[::10], p[::10], R[::10], p[::10], lo_R[::10]))
    seg = evaluate.rpe(p, R, p, lo_R @ fit.T, evaluate.path_length(p), 100.0)
    assert np.median(raw["h"]) > 3.0 and np.median(raw["v"]) > 1.5
    # not exactly 0: yaw and pitch combine to 0.03 deg of roll, which straight steps cannot see
    assert max(seg["h"].max(), seg["v"].max()) < 0.1


def test_pitch_drift_sign():
    t, p, R, _ = curve(T=30.0)                                    # straight part only
    s = evaluate.path_length(p)
    bent = np.array([so3.exp([0, 0.01 * x / 100, 0]) for x in s])
    seg = evaluate.rpe(p, R, p, bent, s, 100.0)
    np.testing.assert_allclose(np.median(seg["rpy"], axis=0), [0, 0.01, 0], atol=2e-4)


def test_correct_elevation():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 10, (100, 3))
    y = cloud.correct_elevation(x, 0.3)
    el = lambda v: np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))    # noqa: E731
    np.testing.assert_allclose(el(y) - el(x), 0.3, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1))
    np.testing.assert_allclose(np.arctan2(y[:, 1], y[:, 0]), np.arctan2(x[:, 1], x[:, 0]))
    np.testing.assert_allclose(cloud.correct_elevation(y, -0.3), x, atol=1e-9)
