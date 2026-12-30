"""Fault injection on recorded data (weeks 11-12, B4). Times are s after the first GT epoch.

Every function returns a changed copy; the originals stay usable for the next scenario."""
from __future__ import annotations

from dataclasses import replace

import numpy as np


def lidar_drop(lo, t0: float, a: float, b: float):
    """No scans between a and b."""
    k = ~((lo.t - t0 > a) & (lo.t - t0 < b))
    return replace(lo, t=lo.t[k], p=lo.p[k], R=lo.R[k], ok=lo.ok[k],
                   ratio=None if lo.ratio is None else lo.ratio[k])


def lidar_slip(lo, t0: float, a: float, b: float, scale: float = 0.8, flagged: bool = True):
    """Corridor / tunnel: between a and b the odometry sees only `scale` of the motion.
    flagged: the ICP reports the lost direction (eigenvalue ratio), as in the S1 corridor."""
    d = np.diff(lo.p, axis=0)
    m = (lo.t[1:] - t0 > a) & (lo.t[1:] - t0 < b)
    d[m] *= scale
    ratio = np.ones(len(lo.t)) if lo.ratio is None else lo.ratio.copy()
    if flagged:
        ratio[1:][m] = 0.003
    return replace(lo, p=lo.p[0] + np.vstack([np.zeros(3), np.cumsum(d, 0)]), ratio=ratio)


def gnss_drop(inp, a: float, b: float):
    t = inp.gnss_t - inp.gt_t[0]
    k = ~((t > a) & (t < b))
    return replace(inp, gnss_t=inp.gnss_t[k], gnss_p=inp.gnss_p[k], gnss_cov=inp.gnss_cov[k])


def gnss_offset(inp, a: float, b: float, offset=(20.0, -20.0, 0.0)):
    """Multipath: fixes between a and b are shifted by a constant, the reported covariance is not."""
    t = inp.gnss_t - inp.gt_t[0]
    p = inp.gnss_p.copy()
    p[(t > a) & (t < b)] += np.asarray(offset, float)
    return replace(inp, gnss_p=p)


# Options of offline.run() that make up B4 = B3 + fault handling
B4 = dict(lo_min_ratio=0.02, max_reject_lo=60, gnss_jump_gate=True, lo_reject_inflate=True)
