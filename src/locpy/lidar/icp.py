"""Point-to-plane ICP, Gauss-Newton with the ESKF's error convention (weeks 9-10, S1).

Pose T = (R, t) maps source (scan) -> target (map), x_m = R x_s + t.
Perturbation, the same as the ESKF error state (`eskf.inject`, order [dp, dtheta]):
    t <- t + dp            (map frame)
    R <- R Exp(dtheta)     (body / scan frame, right perturbation)
so the 6x6 information H and covariance returned here are directly in the ESKF's
(dp, dtheta) coordinates - no adjoint needed for the B3 measurement model.

Residual for source point p_i with nearest map point m_i and map normal n_i:
    r_i = n_i^T (R p_i + t - m_i)
    dr_i/dp      = n_i^T
    dr_i/dtheta  = -n_i^T R [p_i]x      (d(R Exp(th) p)/dth = -R [p]x)

Covariance (optional output): Sigma = s2 * H^-1 with H = J^T W J and
s2 = sum w r^2 / (n - 6). This assumes independent residuals and is known to be
overconfident on real data (S3/B3 will measure a scale factor).

Degeneracy: eigen-decomposition of the information (Zhang et al., ICRA 2016). We
report the translation information with rotation marginalised, I_t = (H^-1)_pp^-1,
because the raw 6x6 eigenvalues mix m and rad units.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .. import so3


def voxel_downsample(xyz: np.ndarray, size: float, mode: str = "point") -> np.ndarray:
    """One point per occupied voxel.

    mode "point": the measured point closest to the voxel centroid (stays on a surface).
    mode "centroid": the centroid - lower noise, but a voxel that straddles a corner
    (wall + ground) gives a point floating off both surfaces, which biased the synthetic
    test by ~0.2 deg pitch / 1 cm (S1 finding), so it is not the default.
    """
    if size <= 0 or len(xyz) == 0:
        return xyz
    keys = np.floor(xyz / size).astype(np.int64)
    keys -= keys.min(axis=0)
    nx, ny, _ = keys.max(axis=0) + 1                      # one integer per voxel: ~5x faster
    key = keys[:, 0] + nx * (keys[:, 1] + ny * keys[:, 2])   # than unique(axis=0)
    order = np.argsort(key, kind="stable")
    ks, ps = key[order], xyz[order]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    cnt = np.diff(np.r_[start, len(ks)])
    cen = np.add.reduceat(ps, start, axis=0) / cnt[:, None]
    if mode == "centroid":
        return cen
    vox = np.repeat(np.arange(len(start)), cnt)
    d2 = np.sum((ps - cen[vox]) ** 2, axis=1)
    # Two points in a voxel are equally far from their mean: take the first in the file, not the
    # one that rounding favours (same choice in C++, S8c)
    hit = np.flatnonzero(d2 <= np.minimum.reduceat(d2, start)[vox] + 1e-9)
    first = np.r_[True, vox[hit][1:] != vox[hit][:-1]]
    return ps[hit[first]]


def fit_planes(nb: np.ndarray, plane_tol: float, min_spread: float):
    """PCA plane of each neighbourhood nb (n, k, 3) -> normal, centroid, valid."""
    c = nb.mean(axis=1)
    e = nb - c[:, None, :]
    C = np.einsum("nki,nkj->nij", e, e) / nb.shape[1]
    lam, vec = np.linalg.eigh(C)
    n = vec[:, :, 0]
    flat = np.max(np.abs(np.einsum("nki,ni->nk", e, n)), axis=1) < plane_tol
    wide = lam[:, 1] > min_spread * lam[:, 2]
    return n, c, flat & wide


@dataclass
class Target:
    """Map points + KD-tree (+ one plane per map point, for plane="map")."""
    xyz: np.ndarray
    tree: cKDTree
    normals: np.ndarray | None = None
    centroids: np.ndarray | None = None
    valid: np.ndarray | None = None
    done: np.ndarray | None = None

    @classmethod
    def build(cls, xyz: np.ndarray) -> "Target":
        return cls(np.asarray(xyz, float), cKDTree(xyz))

    def ensure_planes(self, o: "IcpOptions", idx: np.ndarray) -> None:
        """Fit planes for the map points in idx that have none yet. Lazy: one scan only
        touches ~5 % of a local map, and the map is replaced at every keyframe."""
        if self.normals is None:
            self.normals = np.zeros_like(self.xyz)
            self.centroids = self.xyz.copy()
            self.valid = np.zeros(len(self.xyz), bool)
            self.done = np.zeros(len(self.xyz), bool)
        m = np.unique(idx[~self.done[idx]])
        if not len(m):
            return
        self.done[m] = True
        d, j = self.tree.query(self.xyz[m], k=o.k, distance_upper_bound=o.nb_radius, workers=o.workers)
        ok = np.all(np.isfinite(d), axis=1)
        m, j = m[ok], j[ok]
        if len(m):
            self.normals[m], self.centroids[m], self.valid[m] = fit_planes(
                self.xyz[j], o.plane_tol, o.min_spread)


@dataclass
class IcpOptions:
    max_iter: int = 20
    gate_start: float = 1.0         # correspondence distance gate [m], shrinks each iteration
    gate_end: float = 0.5
    plane: str = "map"              # "query": fit k neighbours of each query (every iteration);
                                    # "map": precomputed plane of the nearest map point (fast)
    k: int = 8                      # map neighbours per query point for the local plane
    nb_radius: float = 2.0          # all k neighbours must lie within this [m] (gate is for the nearest)
    plane_tol: float = 0.1          # reject if any neighbour is farther than this from the plane [m]
    min_spread: float = 0.05        # reject line-like neighbourhoods (one far scan line on a wall)
    kernel: str = "gm"              # "gm" Geman-McClure (default) or "huber"
    kernel_c: float = 0.1           # final kernel scale [m]
    kernel_c_start: float = 1.0     # graduated: c shrinks with the gate (GM with a small c
                                    # from a 1 m-off guess ignores everything and stalls)
    tol_dp: float = 1e-4            # stop when |dp| [m] and |dtheta| [rad] are both below
    tol_dth: float = 1e-5
    workers: int = 1                # KD-tree threads; > 1 does not pay off for ~6k queries


@dataclass
class IcpResult:
    R: np.ndarray
    t: np.ndarray
    H: np.ndarray                   # 6x6 information J^T W J at the solution, order [dp, dtheta]
    cov: np.ndarray                 # s2 * H^-1
    sigma2: float                   # weighted residual variance [m^2]
    rmse: float                     # inlier residual RMS [m]
    n_inlier: int
    inlier_ratio: float
    iterations: int
    converged: bool
    info_t_eig: np.ndarray          # eigenvalues of the marginal translation information (ascending)
    info_t_vec: np.ndarray          # matching eigenvectors (columns), map frame
    info_r_eig: np.ndarray          # same for rotation (body frame)
    info_r_vec: np.ndarray


def _linearize(target: Target, src: np.ndarray, R: np.ndarray, t: np.ndarray,
               gate: float, o: IcpOptions, kc: float | None = None):
    """Residuals r, Jacobians J (n, 6) and IRLS weights w of the matched source points.

    plane="map": plane of the nearest map point (precomputed once per map).
    plane="query": plane fitted to the k map points nearest to the query (FAST-LIO style,
    re-fitted every iteration, ~2x slower, same accuracy in S1).
    Either way a plane is used only if all k neighbours lie within plane_tol of it and
    are not on one line. S1 finding: with k=5, no flatness test and Huber, neighbourhoods
    that straddle a corner (wall foot + ground) gave a ~0.2 deg pitch bias.
    """
    q = src @ R.T + t
    if o.plane == "map":
        d, j = target.tree.query(q, k=1, distance_upper_bound=gate, workers=o.workers)
        ok = np.isfinite(d)
        target.ensure_planes(o, j[ok])
        ok[ok] = target.valid[j[ok]]
        idx = np.flatnonzero(ok)
        n, c = target.normals[j[ok]], target.centroids[j[ok]]
    else:
        d, j = target.tree.query(q, k=o.k, distance_upper_bound=max(gate, o.nb_radius),
                                 workers=o.workers)
        ok = np.all(np.isfinite(d), axis=1) & (d[:, 0] < gate)
        idx = np.flatnonzero(ok)
        n, c, keep = fit_planes(target.xyz[j[ok]], o.plane_tol, o.min_spread)
        idx, n, c = idx[keep], n[keep], c[keep]
    p = src[idx]
    r = np.einsum("ni,ni->n", n, q[idx] - c)
    # dr/dtheta = -n^T R [p]x, as a row vector = (p x (R^T n))^T
    J = np.hstack([n, np.cross(p, n @ R)])
    w = robust_weight(r, o.kernel, o.kernel_c if kc is None else kc)
    return J, r, w, len(src)


def robust_weight(r: np.ndarray, kernel: str, c: float) -> np.ndarray:
    """IRLS weights. Huber's influence never goes back to zero, so a wall point 0.4 m above
    the ground that found ground neighbours keeps pulling. Geman-McClure
    w = (c^2 / (c^2 + r^2))^2 lets such outliers fade out (needs the graduated c)."""
    if kernel == "huber":
        a = np.abs(r)
        return np.where(a <= c, 1.0, c / np.maximum(a, 1e-12))
    return (c * c / (c * c + r * r)) ** 2


def _marginal_eig(Hinv: np.ndarray, sl: slice):
    I = np.linalg.pinv(Hinv[sl, sl])
    lam, vec = np.linalg.eigh((I + I.T) / 2)
    return lam, vec


def register(target: Target, src: np.ndarray, R0: np.ndarray | None = None,
             t0=None, o: IcpOptions | None = None) -> IcpResult:
    """Align source points to the target starting from (R0, t0)."""
    o = o or IcpOptions()
    R = np.eye(3) if R0 is None else np.array(R0, float)
    t = np.zeros(3) if t0 is None else np.array(t0, float)
    converged = False
    it = 0
    for it in range(1, o.max_iter + 1):
        a = min(1.0, (it - 1) / max(1, o.max_iter // 2))
        gate = o.gate_start + a * (o.gate_end - o.gate_start)
        c = o.kernel_c_start * (o.kernel_c / o.kernel_c_start) ** a      # geometric
        J, r, w, _ = _linearize(target, src, R, t, gate, o, c)
        if len(r) < 6:
            break
        H = J.T @ (J * w[:, None])
        g = J.T @ (w * r)
        dx = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        t = t + dx[:3]
        R = R @ so3.exp(dx[3:])
        if a >= 1 and np.linalg.norm(dx[:3]) < o.tol_dp and np.linalg.norm(dx[3:]) < o.tol_dth:
            converged = True
            break
    J, r, w, n_src = _linearize(target, src, R, t, o.gate_end, o)
    H = J.T @ (J * w[:, None])
    n = len(r)
    sigma2 = float(np.sum(w * r * r) / max(n - 6, 1))
    Hinv = np.linalg.pinv(H)
    lt, vt = _marginal_eig(Hinv, slice(0, 3))
    lr, vr = _marginal_eig(Hinv, slice(3, 6))
    return IcpResult(R=R, t=t, H=H, cov=sigma2 * Hinv, sigma2=sigma2,
                     rmse=float(np.sqrt(np.mean(r * r))) if n else np.nan,
                     n_inlier=n, inlier_ratio=n / max(n_src, 1), iterations=it,
                     converged=converged, info_t_eig=lt, info_t_vec=vt,
                     info_r_eig=lr, info_r_vec=vr)


def pose_error(R_est, t_est, R_true, t_true) -> tuple[np.ndarray, np.ndarray]:
    """(dp, dtheta) with the same convention: t_true = t_est + dp, R_true = R_est Exp(dth)."""
    return np.asarray(t_true) - np.asarray(t_est), so3.log(np.asarray(R_est).T @ R_true)
