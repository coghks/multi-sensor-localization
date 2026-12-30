"""Odometry evaluation against ground truth (weeks 9-10, S3)."""
from __future__ import annotations

import numpy as np

from .. import so3


def interp_poses(tq, t, p, R):
    """Positions linearly, rotations on SO(3), at times tq inside [t[0], t[-1]]."""
    k = np.clip(np.searchsorted(t, tq) - 1, 0, len(t) - 2)
    a = (tq - t[k]) / (t[k + 1] - t[k])
    pq = (1 - a)[:, None] * p[k] + a[:, None] * p[k + 1]
    Rq = np.array([R[i] @ so3.exp(u * so3.log(R[i].T @ R[i + 1])) for i, u in zip(k, a)])
    return pq, Rq


def path_length(p) -> np.ndarray:
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def rpe(gt_p, gt_R, p, R, dist, length: float) -> dict:
    """Relative pose error over path segments of `length` m, starts >= 5 m apart.
    h, v: horizontal / vertical error in % of the segment; rot: rotation error [rad] and
    rpy: its signed body components (roll, pitch, yaw), both scaled to 100 m."""
    out = {"i": [], "h": [], "v": [], "rot": [], "rpy": []}
    last = -np.inf
    for i in range(len(dist)):
        if dist[i] - last < 5.0:                          # a stop must not count many times
            continue
        last = dist[i]
        j = int(np.searchsorted(dist, dist[i] + length))
        if j >= len(dist):
            break
        L = dist[j] - dist[i]
        d_gt = gt_R[i].T @ (gt_p[j] - gt_p[i])
        d = R[i].T @ (p[j] - p[i])
        e = gt_R[i] @ (d - d_gt)                          # GT world axes: z is up
        dR = (gt_R[i].T @ gt_R[j]).T @ (R[i].T @ R[j])
        out["i"].append(i)
        out["h"].append(100 * np.hypot(e[0], e[1]) / L)
        out["v"].append(100 * abs(e[2]) / L)
        phi = so3.log(dR) * 100 / L
        out["rot"].append(np.linalg.norm(phi))
        out["rpy"].append(phi)
    return {k: np.array(v, int if k == "i" else float) for k, v in out.items()}


def align(p, gt_p) -> np.ndarray:
    """p after the least-squares rigid transform onto gt_p (Umeyama without scale)."""
    a, b = p.mean(0), gt_p.mean(0)
    U, _, Vt = np.linalg.svd((gt_p - b).T @ (p - a))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return (p - a) @ (U @ S @ Vt).T + b


def straight_steps(gt_t, gt_p, gt_R, p, R, min_speed=4.0, max_turn=np.deg2rad(1.0)) -> dict:
    """Displacements between neighbouring GT epochs in the body frame at the first one."""
    g, l = [], []
    for i in range(len(gt_t) - 1):
        dt = gt_t[i + 1] - gt_t[i]
        turn = np.linalg.norm(so3.log(R[i].T @ R[i + 1]))
        d = gt_R[i].T @ (gt_p[i + 1] - gt_p[i])
        if dt > 1.5 or np.linalg.norm(d) < min_speed * dt or turn > max_turn:
            continue
        g.append(d)
        l.append(R[i].T @ (p[i + 1] - p[i]))
    return {"gt": np.array(g), "lo": np.array(l)}


def mount_rotation(steps: dict) -> np.ndarray:
    """R_ref_lo from straight steps: yaw and pitch that turn the LO displacement onto the GT
    displacement (roll about the direction of travel is not observable)."""
    yaw = lambda d: np.arctan2(d[:, 1], d[:, 0])                                  # noqa: E731
    pitch = lambda d: -np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))             # noqa: E731
    y = np.median(yaw(steps["gt"]) - yaw(steps["lo"]))
    p = np.median(pitch(steps["gt"]) - pitch(steps["lo"]))
    return so3.exp([0, 0, y]) @ so3.exp([0, p, 0])


def mad(x) -> float:
    """Median absolute deviation, scaled to a Gaussian sigma."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def time_offset(t, R, gyro_t, gyro_wz, gap: int = 10, search: float = 0.1, block: float = 60.0):
    """Shift d [s] so that gyro yaw over [t_k + d, t_k+gap + d] matches the LiDAR yaw.
    A constant gyro bias per `block` seconds is removed for every d.
    Returns (d, RMS at d, RMS at 0) in s, rad."""
    ta, tb = t[:-gap], t[gap:]
    ok = (tb - ta) < 0.1 * gap + 0.05
    yaw = np.array([so3.log(R[k].T @ R[k + gap])[2] for k in range(len(t) - gap)])[ok]
    ta, tb = ta[ok], tb[ok]
    c = np.r_[0, np.cumsum(0.5 * (gyro_wz[1:] + gyro_wz[:-1]) * np.diff(gyro_t))]
    b = ((ta - ta[0]) // block).astype(int)
    dT = tb - ta
    den = np.bincount(b, dT * dT)

    def cost(d):
        e = yaw - (np.interp(tb + d, gyro_t, c) - np.interp(ta + d, gyro_t, c))
        e = e - (np.bincount(b, e * dT) / np.where(den > 0, den, 1))[b] * dT
        return np.sqrt(np.mean(e * e))

    ds = np.arange(-search, search + 1e-9, 0.002)
    C = np.array([cost(d) for d in ds])
    i = int(np.argmin(C))
    best = ds[i]
    if 0 < i < len(ds) - 1:
        y0, y1, y2 = C[i - 1:i + 2] ** 2                  # squared cost is a parabola
        best += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * 0.002
    return float(best), float(C[i]), float(cost(0.0))
