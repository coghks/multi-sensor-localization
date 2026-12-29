"""When was each point measured? (weeks 9-10, S2)

Two sources:
  * a per-point `time` field (MU1): read rotation direction, rate and the azimuth at
    which the scan starts straight from it - `rotation_from_time`.
  * no time field (20190428, file order is ring-sorted): only the azimuth is left.
    t_i = t_start + T * frac(spin * (az_i - az_start) / 2 pi) needs the spin direction
    (a property of the HDL-32E, so MU1's answer carries over) and the start azimuth
    (a property of the driver's cut: fixed `cut_angle` or a packet count, in which
    case the start drifts scan to scan). `seam_from_density` looks for the cut:
    a scan that covers more than 360 deg has an azimuth band measured twice.

Azimuth convention: az = atan2(y, x) in the sensor frame, CCW positive seen from above.
spin = +1 CCW, -1 CW.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TWO_PI = 2 * np.pi


def azimuth(xyz: np.ndarray) -> np.ndarray:
    return np.arctan2(xyz[:, 1], xyz[:, 0])


@dataclass
class Rotation:
    rate: float          # d az / dt [rad/s], sign = spin direction
    az_start: float      # azimuth at the earliest point [rad]
    az_end: float
    t_min: float         # time field range [s]
    t_max: float
    fit_rms_deg: float   # how well az(t) is a straight line (per-ring offsets removed)


def rotation_from_time(xyz: np.ndarray, ring: np.ndarray, t: np.ndarray) -> Rotation:
    """Least-squares az = a_ring + rate * t on unwrapped azimuth, per-ring offsets allowed
    (HDL-32E lasers are not all at azimuth 0 and fire with small time offsets)."""
    az = azimuth(xyz)
    o = np.argsort(t, kind="stable")
    rates, res = [], []
    for rg in np.unique(ring):
        m = o[ring[o] == rg]
        if len(m) < 50:
            continue
        u = np.unwrap(az[m])
        A = np.c_[t[m], np.ones(len(m))]
        coef, *_ = np.linalg.lstsq(A, u, rcond=None)
        rates.append((coef[0], len(m)))
        res.append(u - A @ coef)
    rate = float(np.average([r for r, _ in rates], weights=[n for _, n in rates]))
    res = np.concatenate(res) if res else np.array([np.nan])
    i0, i1 = o[0], o[-1]
    return Rotation(rate=rate, az_start=float(az[i0]), az_end=float(az[i1]),
                    t_min=float(t[i0]), t_max=float(t[i1]),
                    fit_rms_deg=float(np.rad2deg(np.sqrt(np.mean(res ** 2)))))


@dataclass
class Seam:
    bin_deg: float
    counts: np.ndarray        # points per azimuth bin, summed over the dense rings
    ratio: np.ndarray         # counts / median
    overlap_deg: float        # width of the band with ~2x density (0 if none)
    center_deg: float         # centre of that band (nan if none)
    gap_deg: float            # width of the band never measured (scan < 360 deg)
    gap_center_deg: float
    res_deg: float            # median azimuth step inside a ring (firing resolution)
    coverage_deg: float       # firings per ring * resolution (> 360 means overlap)


def seam_from_density(xyz: np.ndarray, ring: np.ndarray, bin_deg: float = 1.0,
                      hi: float = 1.6) -> Seam:
    """Find the azimuth band measured twice. Uses the rings that hit something at almost
    every azimuth (the lower half: ground), so missing returns don't look like a seam."""
    az = np.rad2deg(azimuth(xyz))
    rings, cnt = np.unique(ring, return_counts=True)
    dense = rings[cnt >= np.median(cnt)]
    m = np.isin(ring, dense)
    nb = int(round(360 / bin_deg))
    counts = np.bincount(((az[m] + 180) // bin_deg).astype(int) % nb, minlength=nb).astype(float)
    ratio = counts / max(np.median(counts), 1)
    steps = []
    for rg in dense:
        a = np.sort(az[ring == rg])
        d = np.diff(a)
        d = d[d > 1e-4]                                   # duplicates in the overlap have ~0 step
        if len(d):
            steps.append(np.median(d))
    res = float(np.median(steps)) if steps else np.nan
    per_ring = np.median(cnt[np.isin(rings, dense)])

    def band(mask):
        if not mask.any():
            return 0.0, np.nan
        c = np.deg2rad((np.flatnonzero(mask) + 0.5) * bin_deg - 180)   # circular mean
        return float(mask.sum() * bin_deg), float(np.rad2deg(np.arctan2(np.sin(c).mean(),
                                                                        np.cos(c).mean())))
    overlap, center = band(ratio > hi)
    gap, gap_c = band(ratio < 0.2)
    return Seam(bin_deg=bin_deg, counts=counts, ratio=ratio, overlap_deg=overlap,
                center_deg=center, gap_deg=gap, gap_center_deg=gap_c, res_deg=res,
                coverage_deg=float(per_ring * res))


def times_from_order(xyz: np.ndarray, rate: float) -> np.ndarray:
    """Per-point time since the first point, for a cloud stored in firing order.

    Unwrapping the azimuth along the file gives the rotation progress; dividing by the
    spin rate (rad/s, negative for CW) gives time. The running extremum removes the small
    back-steps between lasers of one firing. Needs file order = firing order
    (both UrbanNav bags, S2a), not a ring-sorted cloud (KITTI).
    """
    u = np.unwrap(azimuth(xyz))
    u = np.minimum.accumulate(u) if rate < 0 else np.maximum.accumulate(u)
    return (u - u[0]) / rate


def point_times(xyz: np.ndarray, period: float, spin: int, az_start: float,
                t_start: float = 0.0) -> np.ndarray:
    """Azimuth-only timing: time since t_start for a sensor that starts at az_start."""
    frac = np.mod(spin * (azimuth(xyz) - az_start), TWO_PI) / TWO_PI
    return t_start + period * frac
