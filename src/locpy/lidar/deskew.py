"""Motion compensation inside one LiDAR revolution (weeks 9-10, S2b).

Everything happens in base_link: points are first moved from velo_link to base_link
with the extrinsic, then each point taken at t_i is moved to the base_link pose at the
reference time t_ref:
    x_ref = R_ref_i x_i + p_ref_i
where (R_ref_i, p_ref_i) is the base_link motion from t_ref to t_i, expressed in the
base_link frame at t_ref. Doing it in base_link makes the LiDAR lever arm exact (a rigid
body: rotating about the IMU moves the LiDAR, that is in the motion of base_link).

Motion model (100 ms, so this is enough):
    rotation     gyro (base frame) integrated: R(t) = prod Exp(w_k dt_k)
    translation  constant body-frame velocity v_b at t_ref, rotated with R(t):
                 p(t) = int_{t_ref}^{t} R(s) v_b ds
In B2 v_b comes from the previous LO step (or GT for the S2b check); in B3 from the ESKF.

Point times: `scan_times` turns a RawScan into absolute times, from the time field
(MU1) or from the file order (20190428), see timing.py and docs/lidar.md S2a.
"""
from __future__ import annotations

import numpy as np

from .. import so3
from . import timing


def scan_times(scan, stamp_pos: str, rate: float = np.deg2rad(-3603.0)) -> np.ndarray:
    """Absolute time of every point.

    stamp_pos "start": header.stamp = first point (MU1), "end": = last point (20190428,
    config lidar_stamp). With a time field it is used as is (relative to the stamp).
    """
    if scan.time is not None:
        return scan.stamp + scan.time
    rel = timing.times_from_order(scan.xyz, rate)
    return scan.stamp + rel - (rel[-1] if stamp_pos == "end" else 0.0)


class Motion:
    """Base_link motion relative to t_ref on a fine grid, interpolated per point."""

    def __init__(self, t_ref: float, t0: float, t1: float, gyro_t: np.ndarray, gyro_w: np.ndarray,
                 v_b, dt: float = 0.002):
        """gyro_t/gyro_w: IMU samples (base frame) covering [t0, t1]; v_b body velocity at t_ref."""
        lo, hi = min(t0, t_ref), max(t1, t_ref)
        k0, k1 = int(np.floor((lo - t_ref) / dt)) - 1, int(np.ceil((hi - t_ref) / dt)) + 1
        self.grid = t_ref + dt * np.arange(k0, k1 + 1)            # t_ref is a node
        w = np.stack([np.interp(self.grid, gyro_t, gyro_w[:, k]) for k in range(3)], -1)
        v_b = np.asarray(v_b, float)
        n = len(self.grid)
        R = np.empty((n, 3, 3))
        p = np.empty((n, 3))
        i0 = -k0
        R[i0], p[i0] = np.eye(3), np.zeros(3)
        for i in range(i0 + 1, n):                                  # forward from t_ref
            h = self.grid[i] - self.grid[i - 1]
            Rm = R[i - 1] @ so3.exp(0.5 * h * w[i - 1])           # midpoint for p
            R[i] = R[i - 1] @ so3.exp(h * 0.5 * (w[i - 1] + w[i]))
            p[i] = p[i - 1] + h * Rm @ v_b
        for i in range(i0 - 1, -1, -1):                             # backward from t_ref
            h = self.grid[i + 1] - self.grid[i]
            Rm = R[i + 1] @ so3.exp(-0.5 * h * w[i + 1])
            R[i] = R[i + 1] @ so3.exp(-h * 0.5 * (w[i] + w[i + 1]))
            p[i] = p[i + 1] - h * Rm @ v_b
        self.R, self.p = R, p

    def at(self, t: np.ndarray):
        """(R (N,3,3), p (N,3)) by linear interpolation of p and of the rotation vector
        relative to the left grid node (rotation in 2 ms is tiny)."""
        g = self.grid
        i = np.clip(np.searchsorted(g, t) - 1, 0, len(g) - 2)
        a = ((t - g[i]) / (g[i + 1] - g[i]))[:, None]
        p = (1 - a) * self.p[i] + a * self.p[i + 1]
        # relative rotation between nodes, scaled
        dR = np.einsum("nji,njk->nik", self.R[i], self.R[i + 1])     # R_i^T R_{i+1}
        phi = _log_batch(dR) * a
        R = np.einsum("nij,njk->nik", self.R[i], _exp_batch(phi))
        return R, p


def deskew(xyz_b: np.ndarray, t: np.ndarray, motion: Motion) -> np.ndarray:
    """Points (base frame, each at its own time t) -> base frame at motion's t_ref."""
    # Transform with the two neighbouring grid poses and blend. The chord error is
    # (|w| dt)^2 / 8 * range: 1e-5 m at 1 rad/s, 80 m, 2 ms - and no per-point Exp/Log.
    g = motion.grid
    i = np.clip(np.searchsorted(g, t) - 1, 0, len(g) - 2)
    a = ((t - g[i]) / (g[i + 1] - g[i]))[:, None]
    x0 = np.einsum("nij,nj->ni", motion.R[i], xyz_b) + motion.p[i]
    x1 = np.einsum("nij,nj->ni", motion.R[i + 1], xyz_b) + motion.p[i + 1]
    return (1 - a) * x0 + a * x1


# ------------------------------------------------------------------ batched SO(3)

def _exp_batch(phi: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(phi, axis=1)
    K = np.zeros((len(phi), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -phi[:, 2], phi[:, 1], -phi[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = phi[:, 2], -phi[:, 1], phi[:, 0]
    small = th < 1e-8
    ts = np.where(small, 1.0, th)
    A = np.where(small, 1.0, np.sin(ts) / ts)[:, None, None]
    B = np.where(small, 0.5, (1 - np.cos(ts)) / ts ** 2)[:, None, None]
    return np.eye(3) + A * K + B * K @ K


def _log_batch(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1) / 2
    s = np.where(th < 1e-8, 1.0, th / np.maximum(np.sin(th), 1e-12))
    return v * s[:, None]                                          # angles here are << pi
