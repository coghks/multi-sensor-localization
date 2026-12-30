import numpy as np
import pytest

from locpy import so3
from locpy.lidar import mounting

DEG = np.pi / 180
G = 9.79


def drive(T=240.0, rate=100.0):
    """Closed-form yaw rate and speed (stop and go, left and right turns), integrated at 1 kHz."""
    h = 1e-3
    t = np.arange(0, T, h)
    v = 5 + 4 * np.sin(2 * np.pi * t / 23)
    dv = 4 * 2 * np.pi / 23 * np.cos(2 * np.pi * t / 23)
    wz = 0.25 * np.sin(2 * np.pi * t / 31) + 0.05
    psi = np.r_[0, np.cumsum(0.5 * (wz[1:] + wz[:-1]) * h)]
    vel = np.c_[v * np.cos(psi), v * np.sin(psi), 0 * t]
    p = np.vstack([np.zeros(3), np.cumsum(0.5 * (vel[1:] + vel[:-1]) * h, 0)])
    f = np.c_[dv, v * wz, np.full(len(t), G)]
    s = slice(None, None, int(1000 / rate))
    n = slice(100, None, 1000)
    R = np.array([so3.exp([0, 0, a]) for a in psi[n]])
    return t[s], np.c_[0 * t, 0 * t, wz][s], f[s], t[n], p[n], R


@pytest.mark.parametrize("yaw", [0.0, 1.5, -2.0])
def test_yaw_with_noise_bias_tilt_lever(yaw):
    ti, w, f, t, p, R = drive()
    rng = np.random.default_rng(1)
    w = w + [0.001, -0.002, -0.0026] + rng.normal(0, 0.005, w.shape)
    f = f + [0.12, -0.08, 0.05] + rng.normal(0, 0.1, f.shape)          # bias, or the same as a mounting tilt
    X = so3.exp([0, 0, yaw * DEG])                                     # R_imu_src
    l = np.array([0.5, -0.2, 0])
    ps = p + R @ l + rng.normal(0, 0.01, p.shape)
    Rs = np.array([r @ X @ so3.exp(rng.normal(0, 0.03 * DEG, 3)) for r in R])
    r = mounting.imu_yaw(t, ps, Rs, ti, w, f)
    assert abs(r["yaw"] / DEG - yaw) < 0.15
    assert r["std"] / DEG < 0.15


def test_yaw_ignores_position_steps():
    ti, w, f, t, p, R = drive()
    p = p.copy()
    p[60:] += [1.0, -0.5, 4.0]
    p[150:] -= [0.5, 2.0, 3.0]
    r = mounting.imu_yaw(t, p, R, ti, w, f)
    assert abs(r["yaw"] / DEG) < 0.1


@pytest.mark.parametrize("who", ["gt", "lo"])
def test_gt_steps_tells_who_moved(who):
    t = np.arange(0, 60.0)
    v = np.tile([5.0, 0, 0.1], (60, 1))
    p = t[:, None] * [5.0, 0, 0.1]
    gt, lo = p.copy(), p.copy()
    (gt if who == "gt" else lo)[30:] += [0, 0, 4.0]
    g = mounting.gt_steps(t, gt, v, lo)
    k = np.argmax(np.abs(g["lo"][:, 2]))
    assert abs(g["lo"][k, 2]) == pytest.approx(4.0)
    assert g["vel"][k, 2] == pytest.approx(-4.0 if who == "gt" else 0.0, abs=1e-9)
