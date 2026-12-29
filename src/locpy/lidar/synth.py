"""Synthetic spinning-LiDAR scans by ray casting simple scenes (weeks 9-10, S1).

Scene = ground plane z = 0 + axis-aligned boxes (buildings, cars) + vertical cylinders
(poles, trees). Ray casting is exact, so a registration error comes only from the
range noise and from sampling (two scans never hit the same surface points).

Sensor model: Velodyne HDL-32E-like, 32 rings from -30.67 to +10.67 deg, one firing per
azimuth step for all rings. Each ray gets its own firing time inside the revolution:
  t_i = t0 + T * frac(spin * (az_i - az0) / 2 pi),  spin = -1 clockwise (seen from above)
and the sensor pose at t_i comes from `pose_fn(t)`. A point is reported in the sensor
frame *at its own firing time* - this is what a real LiDAR outputs and what deskew
(S2) has to undo. With a constant pose_fn the scan is distortion free.

Frames: T = (R, t) maps sensor -> world, x_w = R x_s + t.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

HDL32_ELEV_DEG = np.linspace(-30.67, 10.67, 32)


@dataclass
class Scene:
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3)))   # (M, [lo, hi], xyz)
    cylinders: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # (K, [cx, cy, r, h])
    ground: bool = True


@dataclass
class Scan:
    xyz: np.ndarray     # (N, 3) sensor frame at each point's firing time
    t: np.ndarray       # (N,) absolute firing time
    ring: np.ndarray    # (N,) 0..31, bottom to top
    az: np.ndarray      # (N,) azimuth in the sensor frame [rad], atan2(y, x)


def rz(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return rz(yaw) @ Ry @ Rx


# ------------------------------------------------------------------ scenes

def street(length: float = 400.0, half_width: float = 10.0, seed: int = 0) -> Scene:
    """Road along +x (x in [-50, length]), building rows on both sides.

    Facades have random setbacks and gaps, parked cars and poles at irregular spacing,
    so the along-road translation is observable (unlike `corridor`).
    """
    rng = np.random.default_rng(seed)
    boxes, cyl = [], []
    for side in (-1, 1):
        x = -50.0
        while x < length:
            w = rng.uniform(8, 25)
            if rng.random() > 0.15:                       # 15 % gaps (side streets)
                y0 = half_width + rng.uniform(0, 3)       # setback
                y1 = y0 + rng.uniform(8, 20)
                h = rng.uniform(8, 40)
                lo = [x, min(side * y0, side * y1), 0.0]
                hi = [x + w, max(side * y0, side * y1), h]
                boxes.append([lo, hi])
            x += w + rng.uniform(0, 2)
        x = -50.0
        while x < length:                                 # parked cars on the curb
            x += rng.uniform(6, 30)
            yc = side * (half_width - 2.0)
            boxes.append([[x, yc - 0.9, 0.0], [x + 4.5, yc + 0.9, 1.5]])
        x = -50.0
        while x < length:                                 # poles / trees
            x += rng.uniform(8, 20)
            cyl.append([x, side * (half_width - 0.5), rng.uniform(0.1, 0.4), rng.uniform(4, 9)])
    return Scene(np.array(boxes, float), np.array(cyl, float))


def corridor(length: float = 400.0, half_width: float = 6.0) -> Scene:
    """Ground + two infinitely long smooth walls: translation along x is unobservable."""
    L = 1e4
    boxes = [[[-L, half_width, 0.0], [L, half_width + 1.0, 20.0]],
             [[-L, -half_width - 1.0, 0.0], [L, -half_width, 20.0]]]
    return Scene(np.array(boxes, float))


def plaza(r_free: float = 30.0, extent: float = 90.0, seed: int = 0) -> Scene:
    """Open square for a circular drive: buildings outside r_free, a few pillars inside."""
    rng = np.random.default_rng(seed)
    boxes, cyl = [], []
    while len(boxes) < 40:
        c = rng.uniform(-extent, extent, 2)
        s = rng.uniform(5, 20, 2)
        if np.min(np.abs(c)) - s.max() / 2 < -extent or np.hypot(*c) - np.hypot(*s) / 2 < r_free:
            continue
        boxes.append([[c[0] - s[0] / 2, c[1] - s[1] / 2, 0.0],
                      [c[0] + s[0] / 2, c[1] + s[1] / 2, rng.uniform(6, 30)]])
    for a in np.linspace(0, 2 * np.pi, 7)[:-1]:
        cyl.append([4 * np.cos(a), 4 * np.sin(a), 0.5, 6.0])
    return Scene(np.array(boxes, float), np.array(cyl, float))


# ------------------------------------------------------------------ ray casting

def raycast(scene: Scene, o: np.ndarray, d: np.ndarray, max_range: float) -> np.ndarray:
    """Distance along unit rays (o, d: (N, 3) world). inf where nothing is hit."""
    N = len(o)
    best = np.full(N, np.inf)
    if scene.ground:
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = -o[:, 2] / d[:, 2]
        ok = (d[:, 2] < -1e-9) & (tg > 0)
        best[ok] = tg[ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
    for lo, hi in scene.boxes:                            # slab method
        t1 = (lo - o) * inv
        t2 = (hi - o) * inv
        tn = np.nanmax(np.minimum(t1, t2), axis=1)
        tf = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tf >= tn) & (tn > 1e-6) & (tn < best)
        best[hit] = tn[hit]
    for cx, cy, r, h in scene.cylinders:                  # vertical, base at z = 0
        ox, oy = o[:, 0] - cx, o[:, 1] - cy
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        b = 2 * (ox * d[:, 0] + oy * d[:, 1])
        c = ox ** 2 + oy ** 2 - r * r
        disc = b * b - 4 * a * c
        ok = (disc > 0) & (a > 1e-12)
        tc = np.full(N, np.inf)
        tc[ok] = (-b[ok] - np.sqrt(disc[ok])) / (2 * a[ok])
        z = o[:, 2] + tc * d[:, 2]
        hit = ok & (tc > 1e-6) & (z >= 0) & (z <= h) & (tc < best)
        best[hit] = tc[hit]
    best[best > max_range] = np.inf
    return best


def scan(scene: Scene, pose_fn: Callable[[float], tuple[np.ndarray, np.ndarray]],
         t0: float = 0.0, period: float = 0.1, az_step_deg: float = 0.2,
         spin: int = -1, az0: float = 0.0, range_noise: float = 0.02,
         max_range: float = 80.0, min_range: float = 1.0, seed: int | None = 0,
         elev_deg: np.ndarray = HDL32_ELEV_DEG, coverage_deg: float = 360.0) -> Scan:
    """One revolution starting at t0. pose_fn(t) -> (R, t) sensor -> world.

    coverage_deg != 360 cuts the scan like a packet-count driver does (overlap or gap at
    the seam); period stays the time of one full 360 deg turn."""
    rng = np.random.default_rng(seed)
    n_rev = int(round(360.0 / az_step_deg))
    k = np.arange(int(round(coverage_deg / az_step_deg)))
    az = np.mod(az0 + spin * 2 * np.pi * k / n_rev + np.pi, 2 * np.pi) - np.pi
    tk = t0 + period * k / n_rev
    el = np.deg2rad(elev_deg)
    A, E = np.meshgrid(az, el, indexing="ij")             # (n_az, 32)
    T = np.repeat(tk, len(el))
    ring = np.tile(np.arange(len(el)), len(k))
    d_s = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)

    # One pose per firing (all rings fire together), applied to its 32 rays.
    Rs, ts = zip(*(pose_fn(float(x)) for x in tk))
    Rs = np.repeat(np.array(Rs), len(el), axis=0)
    ts = np.repeat(np.array(ts), len(el), axis=0)
    d_w = np.einsum("nij,nj->ni", Rs, d_s)
    rng_true = raycast(scene, ts, d_w, max_range)
    ok = np.isfinite(rng_true) & (rng_true > min_range)
    r = rng_true[ok] + (rng.normal(0, range_noise, ok.sum()) if range_noise > 0 else 0)
    xyz = d_s[ok] * r[:, None]
    return Scan(xyz=xyz, t=T[ok], ring=ring[ok], az=np.arctan2(xyz[:, 1], xyz[:, 0]))


def shifted(scene: Scene, d) -> Scene:
    """Scene moved by d (x, y only: the ground stays at z = 0)."""
    d = np.array([d[0], d[1], 0.0])
    cyl = scene.cylinders.copy()
    cyl[:, :2] += d[:2]
    return Scene(scene.boxes + d, cyl, scene.ground)


def static_pose(R: np.ndarray, t) -> Callable[[float], tuple[np.ndarray, np.ndarray]]:
    t = np.asarray(t, float)
    return lambda _: (R, t)
