"""Synthetic GNSS-IMU data with analytic truth (weeks 5-6 completion tests).

Each scenario gives truth p, v, a (world) and R, w (body rate) as closed-form functions
of time, so the IMU samples carry no integration error of their own:
  f_b = R^T (a - g_w),  w_b = w
Noise and biases are then added with the same model the filter assumes (NoiseParams).

Scenarios (the plan's "stationary / straight / rotation"):
  still     parked, slightly tilted
  straight  heading 30 deg, along-track accel 1.0 sin(2 pi t / 20) m/s^2
  circle    radius 20 m at 5 m/s (yaw rate 0.25 rad/s, centripetal 1.25 m/s^2)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import eskf, so3


@dataclass
class Truth:
    t: np.ndarray       # (N,)
    p: np.ndarray       # (N, 3) world
    v: np.ndarray       # (N, 3)
    R: np.ndarray       # (N, 3, 3) body -> world
    w: np.ndarray       # (N, 3) body angular rate (true)
    f: np.ndarray       # (N, 3) body specific force (true)


def _rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_truth(kind: str, T: float = 120.0, rate: float = 100.0, g: float = 9.79) -> Truth:
    t = np.arange(0.0, T + 1e-9, 1.0 / rate)
    N = len(t)
    gw = eskf.gravity(g)
    p = np.zeros((N, 3)); v = np.zeros((N, 3)); a = np.zeros((N, 3))
    R = np.zeros((N, 3, 3)); w = np.zeros((N, 3))
    if kind == "still":
        R[:] = so3.exp([0.02, -0.01, 0.8])
    elif kind == "straight":
        psi = np.deg2rad(30.0)
        u = np.array([np.cos(psi), np.sin(psi), 0.0])
        A, Om = 1.0, 2 * np.pi / 20.0
        acc = A * np.sin(Om * t)
        spd = 2.0 + A / Om * (1 - np.cos(Om * t))          # starts at 2 m/s, never < 0
        s = 2.0 * t + A / Om * (t - np.sin(Om * t) / Om)
        p, v, a = s[:, None] * u, spd[:, None] * u, acc[:, None] * u
        R[:] = _rz(psi)
    elif kind == "circle":
        r, V = 20.0, 5.0
        om = V / r
        psi = om * t
        p = np.stack([r * np.sin(psi), r * (1 - np.cos(psi)), 0 * t], axis=1)
        v = np.stack([V * np.cos(psi), V * np.sin(psi), 0 * t], axis=1)
        a = np.stack([-V * om * np.sin(psi), V * om * np.cos(psi), 0 * t], axis=1)
        R = np.array([_rz(ps) for ps in psi])
        w[:, 2] = om
    else:
        raise ValueError(kind)
    f = np.einsum("nji,nj->ni", R, a - gw)                 # R^T (a - g)
    return Truth(t, p, v, R, w, f)


@dataclass
class SensorData:
    truth: Truth
    w_m: np.ndarray          # (N, 3) gyro readings
    f_m: np.ndarray          # (N, 3) accel readings
    ba: np.ndarray           # (N, 3) true accel bias
    bg: np.ndarray           # (N, 3) true gyro bias
    gnss_idx: np.ndarray     # sample indices with a GNSS fix
    gnss: np.ndarray         # (M, 3) antenna position readings


def make_sensors(tr: Truth, noise: eskf.NoiseParams, ba0, bg0, gnss_rate: float = 1.0,
                 gnss_sigma: float = 1.0, lever_arm=(0.0, 0.0, 0.0), seed: int = 0,
                 outage=None) -> SensorData:
    rng = np.random.default_rng(seed)
    N = len(tr.t)
    dt = tr.t[1] - tr.t[0]
    ba = np.asarray(ba0, float) + np.cumsum(rng.normal(0, noise.acc_w * np.sqrt(dt), (N, 3)), 0)
    bg = np.asarray(bg0, float) + np.cumsum(rng.normal(0, noise.gyr_w * np.sqrt(dt), (N, 3)), 0)
    f_m = tr.f + ba + rng.normal(0, noise.acc_n / np.sqrt(dt), (N, 3))
    w_m = tr.w + bg + rng.normal(0, noise.gyr_n / np.sqrt(dt), (N, 3))
    k = int(round(1.0 / (gnss_rate * dt)))
    idx = np.arange(k, N, k)
    if outage is not None:
        idx = idx[(tr.t[idx] <= outage[0]) | (tr.t[idx] >= outage[1])]
    l = np.asarray(lever_arm, float)
    gnss = tr.p[idx] + np.einsum("nij,j->ni", tr.R[idx], l) \
        + rng.normal(0, gnss_sigma, (len(idx), 3))
    return SensorData(tr, w_m, f_m, ba, bg, idx, gnss)


def truth_state(sd: SensorData, i: int) -> eskf.NominalState:
    tr = sd.truth
    return eskf.NominalState(p=tr.p[i].copy(), v=tr.v[i].copy(),
                             q=so3.R_to_quat(tr.R[i]), ba=sd.ba[i].copy(),
                             bg=sd.bg[i].copy())


def run_filter(sd: SensorData, P0, noise: eskf.NoiseParams, gnss_sigma: float = 1.0,
               lever_arm=(0.0, 0.0, 0.0), g: float = 9.79, seed: int = 100,
               init_error: bool = True) -> dict:
    """Start from truth + an error drawn from P0 (so P0 is honest), run predict/update.
    Returns per-sample errors dx = truth (-) estimate, sigmas, NEES and GNSS NIS."""
    rng = np.random.default_rng(seed)
    P0 = np.asarray(P0, float)
    x0 = truth_state(sd, 0)
    if init_error:
        x0 = eskf.inject(x0, -rng.multivariate_normal(np.zeros(eskf.N_ERR), P0))
    f = eskf.ESKF(x0, P0, noise, g=g, lever_arm=lever_arm)
    t = sd.truth.t
    N = len(t)
    err = np.zeros((N, eskf.N_ERR)); sig = np.zeros((N, eskf.N_ERR)); nees = np.zeros(N)
    gnss_at = {int(i): j for j, i in enumerate(sd.gnss_idx)}
    nis = []
    for i in range(N):
        if i > 0:
            f.predict(sd.w_m[i - 1], sd.f_m[i - 1], sd.w_m[i], sd.f_m[i], t[i] - t[i - 1])
        if i in gnss_at:
            nis.append(f.update_gnss(sd.gnss[gnss_at[i]], gnss_sigma ** 2).nis)
        e = eskf.difference(truth_state(sd, i), f.x)
        err[i] = e
        sig[i] = np.sqrt(np.diag(f.P))
        nees[i] = e @ np.linalg.solve(f.P, e)
    return dict(t=t, err=err, sig=sig, nees=nees, nis=np.array(nis), x=f.x, P=f.P)


def default_P0() -> np.ndarray:
    s = np.r_[[1.0] * 3, [0.5] * 3, np.deg2rad([2, 2, 10]), [0.05] * 3, [0.005] * 3]
    return np.diag(s ** 2)
