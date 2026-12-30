"""Mounting yaw of a pose source against the IMU, and ground-truth position steps (weeks 9-10, S4).

imu_yaw uses only poses (LiDAR odometry or GT) and the raw IMU. The acceleration seen by the poses
(change of displacement between neighbouring 1 s steps) must be the one the accelerometer measured.
With X = Rz(yaw) = R_imu_src and the IMU preintegrated from node k (dR, dv, dp):

  (p_k+1 - p_k)/T2 - (p_k - p_k-1)/T1
      = g (T1+T2)/2 + R_k X' dp_k / T2 + R_k-1 X' (dv_k-1 - dp_k-1 / T1)

Braking, accelerating and turning make this observable (a mounting yaw of 1 deg turns a 2 m/s^2
braking into 3.5 cm/s^2 sideways). Unknowns: yaw, accelerometer bias (a mounting roll/pitch looks the
same, so neither is reported), gravity per block, horizontal lever arm.
"""
from __future__ import annotations

import numpy as np

from .. import so3
from .deskew import _exp_batch

Z = np.array([0.0, 0.0, 1.0])


def preintegrate(t0: float, t1: float, imu_t, w, f):
    """dR, dv, dp and their bias Jacobians (J_v, J_p: d/d b_acc) from t0 to t1, midpoint rule."""
    i0, i1 = np.searchsorted(imu_t, t0, "right"), np.searchsorted(imu_t, t1, "left")
    ts = np.r_[t0, imu_t[i0:i1], t1]
    sl = slice(max(i0 - 1, 0), i1 + 1)
    W = np.stack([np.interp(ts, imu_t[sl], w[sl, k]) for k in range(3)], 1)
    F = np.stack([np.interp(ts, imu_t[sl], f[sl, k]) for k in range(3)], 1)
    h = np.diff(ts)
    E = _exp_batch(0.5 * (W[1:] + W[:-1]) * h[:, None])
    R = np.empty((len(ts), 3, 3))
    R[0] = np.eye(3)
    for k in range(len(h)):
        R[k + 1] = R[k] @ E[k]
    aW = np.einsum("nij,nj->ni", R, F)
    a = 0.5 * (aW[1:] + aW[:-1]).reshape(-1, 3, 1)
    A = -0.5 * (R[1:] + R[:-1])
    x = np.concatenate([a, A], axis=2) * h[:, None, None]   # increments of [dv | Jv]
    v = np.cumsum(x, axis=0)
    p = np.sum((v - 0.5 * x) * h[:, None, None], axis=0)
    return R[-1], v[-1, :, 0], p[:, 0], v[-1, :, 1:], p[:, 1:]


def gyro_bias(t, R, pre, max_rate: float = 0.02) -> np.ndarray:
    """Median of gyro minus pose rotation over the nearly straight / parked intervals [rad/s]."""
    r = np.array([(so3.log(q[0]) - so3.log(R[k].T @ R[k + 1])) / (t[k + 1] - t[k])
                  for k, q in enumerate(pre) if q is not None])
    g = np.array([np.linalg.norm(so3.log(q[0])) / (t[k + 1] - t[k]) for k, q in enumerate(pre) if q is not None])
    return np.median(r[g < max_rate], axis=0) if np.sum(g < max_rate) >= 5 else np.zeros(3)


def imu_yaw(t, p, R, imu_t, w, f, block: float = 60.0, iters: int = 15) -> dict:
    """R_imu_src = Rz(yaw) from poses about 1 s apart. Returns yaw, std [rad], lever (x, y) [m], n.

    std is from the residuals and ignores time correlation: compare several parts of the run."""
    def run(bg):
        out = []
        for k in range(len(t) - 1):
            dt = t[k + 1] - t[k]
            i = np.searchsorted(imu_t, [t[k], t[k + 1]])
            gap = i[0] == 0 or i[1] >= len(imu_t) or np.max(np.diff(imu_t[i[0] - 1:i[1] + 1])) > 0.05
            out.append(None if dt > 1.5 or dt < 0.3 or gap else preintegrate(t[k], t[k + 1], imu_t, w - bg, f))
        return out

    pre = run(np.zeros(3))
    pre = run(gyro_bias(t, R, pre))
    ks = [k for k in range(1, len(t) - 1) if pre[k] is not None and pre[k - 1] is not None]
    if len(ks) < 20:
        return {"yaw": np.nan, "std": np.nan, "lever": np.full(2, np.nan), "n": len(ks)}
    blk = ((t[ks] - t[ks[0]]) // block).astype(int)
    blk = np.unique(blk, return_inverse=True)[1]
    nb = blk.max() + 1
    T1, T2 = t[ks] - t[np.array(ks) - 1], t[np.array(ks) + 1] - t[ks]
    n = 1 + 3 + 2 + 3 * nb                                 # yaw, acc bias, lever, gravity per block
    yaw = 0.0
    wt = np.ones(len(ks))
    for _ in range(iters):
        X = so3.exp(Z * yaw)
        H, y = np.zeros((len(ks), 3, n)), np.zeros((len(ks), 3))
        for i, k in enumerate(ks):
            _, _, dp1, _, Jp1 = pre[k]
            _, dv0, dp0, Jv0, Jp0 = pre[k - 1]
            A, B = R[k] @ X.T, R[k - 1] @ X.T
            u, s = dp1 / T2[i], dv0 - dp0 / T1[i]
            y[i] = (p[k + 1] - p[k]) / T2[i] - (p[k] - p[k - 1]) / T1[i] - A @ u - B @ s
            H[i, :, 0] = -(A @ np.cross(Z, u) + B @ np.cross(Z, s))
            H[i, :, 1:4] = A @ Jp1 / T2[i] + B @ (Jv0 - Jp0 / T1[i])
            # the source tracks a point l away from the IMU: p_src = p_imu + R l
            H[i, :, 4:6] = ((R[k + 1] - R[k]) / T2[i] - (R[k] - R[k - 1]) / T1[i])[:, :2]
            j = 6 + 3 * blk[i]
            H[i, :, j:j + 3] = np.eye(3) * (T1[i] + T2[i]) / 2
        W = np.repeat(wt, 3)
        Hf = H.reshape(-1, n)
        N = Hf.T @ (Hf * W[:, None]) + np.diag([0] + [1e-6] * (n - 1))
        x = np.linalg.solve(N, Hf.T @ (W * y.ravel()))
        yaw += x[0]
        r = np.linalg.norm((y.ravel() - Hf @ x).reshape(-1, 3), axis=1)
        sig = max(np.median(r) / 1.54, 1e-6)               # median of a 3-D Gaussian norm
        wt = 1 / (1 + (r / (3 * sig)) ** 2) ** 2           # Geman-McClure: GT steps must not count
        if abs(x[0]) < 1e-7:
            break
    return {"yaw": float(yaw), "std": float(sig * np.sqrt(np.linalg.inv(N)[0, 0])), "lever": x[4:6], "n": len(ks)}


def gt_steps(gt_t, gt_p, gt_v, lo_p, window: float = 5.0) -> dict:
    """Who moved? Over `window` s: change of LO - GT position, and of GT velocity integral - GT position.

    The second one uses the ground truth alone. If both show the same step, GT corrected its own
    position there (an INS does that when good GNSS comes back). lo_p: LO aligned to GT, at gt_t."""
    dt = np.diff(gt_t)
    vi = np.vstack([np.zeros(3), np.cumsum(0.5 * (gt_v[1:] + gt_v[:-1]) * dt[:, None], 0)]) + gt_p[0]
    j = np.searchsorted(gt_t, gt_t + window)
    i = np.flatnonzero(j < len(gt_t))
    j = j[i]
    a, b = lo_p - gt_p, vi - gt_p
    return {"i": i, "j": j, "lo": a[j] - a[i], "vel": b[j] - b[i], "vi": vi}
