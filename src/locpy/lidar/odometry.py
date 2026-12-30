"""Scan-to-local-map LiDAR odometry (weeks 9-10, S3 = B2).

Per scan:  deskew -> prior -> point-to-plane ICP against the local map -> keyframe?
State: pose T_odom_base at the scan's reference time (its last point).

Two initial-guess variants (docs/lidar.md 2.5); they differ only in the rotation source,
for the prior and for the deskew:
  init="gyro"  B2b: integrated gyro
  init="cv"    B2a: constant rate = previous LO increment (LiDAR only)
Translation is constant velocity from the previous LO increment in both.

Local map = the last kf_max keyframes, voxelised, rebuilt only when a keyframe is added.
If ICP is implausible the prior is used for that scan and `fallback` is set: a wrong pose
must not enter the map silently.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .. import so3
from . import deskew as dsk
from . import icp


@dataclass
class OdomOptions:
    init: str = "gyro"
    voxel: float = 0.5
    kf_dist: float = 1.0                 # new keyframe after this translation [m] ...
    kf_angle: float = np.deg2rad(10.0)   # ... or rotation
    kf_max: int = 20
    min_inliers: int = 300
    max_corr_t: float = 1.0              # ICP further than this from the prior -> fallback [m]
    max_corr_r: float = np.deg2rad(5.0)
    deskew: bool = True
    # The prior is good to a few cm (constant velocity over 0.1 s), so fewer graduated steps
    # and a tighter start than the stand-alone defaults.
    icp: icp.IcpOptions = field(default_factory=lambda: icp.IcpOptions(
        max_iter=12, kernel_c_start=0.5, tol_dp=1e-3, tol_dth=1e-4, workers=-1))


@dataclass
class OdomStep:
    t: float
    R: np.ndarray                        # T_odom_base
    p: np.ndarray
    dR: np.ndarray                       # increment from the previous scan
    dp: np.ndarray
    res: icp.IcpResult | None            # None for the first scan
    fallback: bool
    keyframe: bool


class LidarOdometry:
    def __init__(self, o: OdomOptions | None = None, R0=None, p0=None, v0=None):
        self.o = o or OdomOptions()
        self.R = np.eye(3) if R0 is None else np.array(R0, float)
        self.p = np.zeros(3) if p0 is None else np.array(p0, float)
        self.v_b = np.zeros(3) if v0 is None else np.array(v0, float)   # body velocity
        self.w_b = np.zeros(3)                                          # rate of the last increment
        self.t: float | None = None
        self.kfs: deque = deque(maxlen=self.o.kf_max)
        self.kf_pose = None
        self.map: icp.Target | None = None

    def _rates(self, a: float, b: float, gyro_t, gyro_w):
        if self.o.init == "gyro":
            i = max(np.searchsorted(gyro_t, a) - 2, 0)
            j = np.searchsorted(gyro_t, b) + 2
            return gyro_t[i:j], gyro_w[i:j]
        return np.array([a - 1.0, b + 1.0]), np.tile(self.w_b, (2, 1))

    def step(self, pts_b: np.ndarray, t_pts: np.ndarray, gyro_t=None, gyro_w=None) -> OdomStep:
        """pts_b: cropped scan in base_link, each point at its own time t_pts."""
        o = self.o
        t1 = float(t_pts.max())
        if o.deskew:
            gt, gw = self._rates(float(t_pts.min()), t1, gyro_t, gyro_w)
            pts_b = dsk.deskew(pts_b, t_pts, dsk.Motion(t1, float(t_pts.min()), t1, gt, gw, self.v_b))
        src = icp.voxel_downsample(pts_b, o.voxel)
        if self.map is None:
            self.t = t1
            self._add_keyframe(src)
            return OdomStep(t1, self.R, self.p, np.eye(3), np.zeros(3), None, False, True)

        dt = t1 - self.t
        gt, gw = self._rates(self.t, t1, gyro_t, gyro_w)
        Rm, pm = dsk.Motion(self.t, self.t, t1, gt, gw, self.v_b).at(np.array([t1]))
        Rp, pp = self.R @ Rm[0], self.p + self.R @ pm[0]
        res = icp.register(self.map, src, Rp, pp, o.icp)
        bad = (res.n_inlier < o.min_inliers or np.linalg.norm(res.t - pp) > o.max_corr_t
               or np.linalg.norm(so3.log(Rp.T @ res.R)) > o.max_corr_r)
        R1, p1 = (Rp, pp) if bad else (res.R, res.t)
        dR, dp = self.R.T @ R1, self.R.T @ (p1 - self.p)
        phi = so3.log(dR)
        self.w_b = phi / dt
        self.v_b = so3.exp(-0.5 * phi) @ dp / dt       # chord direction = heading at mid-interval
        self.R, self.p, self.t = R1, p1, t1
        d_kf = np.linalg.norm(p1 - self.kf_pose[1])
        a_kf = np.linalg.norm(so3.log(self.kf_pose[0].T @ R1))
        kf = not bad and (d_kf > o.kf_dist or a_kf > o.kf_angle)
        if kf:
            self._add_keyframe(src)
        return OdomStep(t1, R1, p1, dR, dp, res, bad, kf)

    def _add_keyframe(self, src: np.ndarray) -> None:
        self.kfs.append(src @ self.R.T + self.p)
        self.kf_pose = (self.R, self.p)
        self.map = icp.Target.build(icp.voxel_downsample(np.concatenate(self.kfs), self.o.voxel))
