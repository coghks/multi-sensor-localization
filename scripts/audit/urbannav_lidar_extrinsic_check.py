#!/usr/bin/env python3
"""UrbanNav LiDAR extrinsic check (G0): what the data can and cannot say about body_T_LiDAR.

Usage:
    python urbannav_lidar_extrinsic_check.py ~/data/urbannav/1/2019-04-28-20-58-02.bag \
        [--delta 2.29] [--R "0,-1,0;1,0,0;0,0,1"]

body = IMU (RFU). --R = rotation of body_T_LiDAR (x_body = R x_lidar + t), default the
yaml's Rz(+90). --delta = host - UTC [s] (IMU audit [5]) to map GT times onto LiDAR stamps.

  [1] ground plane at stops (GT speed < 0.05 m/s): RANSAC on low points, 4-20 m.
      n_L = plane normal (LiDAR frame), h = LiDAR height above ground.
      R n_L vs body up (0,0,1): the vehicle sits on the road, so road normal in body
      frame ~ body up regardless of road slope -> angle = LiDAR-vs-IMU tilt error of R.
  [2] forward direction while driving straight: BEV occupancy of non-ground points,
      scan k vs k+N, FFT phase correlation -> world shift s, vehicle motion m = -s in
      LiDAR frame. Expect R m ~ body +y (forward) and |m| ~ GT distance.
  [3] vertical offset t_z: NOT observable here (lever arm along the yaw axis gives
      w x r = 0). Prints h and what each sign of t_z implies -> settle with a photo.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

GPS_EPOCH, LEAP, WEEK = 315964800, 18, 604800
rng = np.random.default_rng(0)


def cloud_xyz(m) -> np.ndarray:
    off = {f.name: f.offset for f in m.fields}
    dt = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                   "offsets": [off["x"], off["y"], off["z"]], "itemsize": m.point_step})
    a = np.frombuffer(bytes(m.data), dtype=dt, count=m.width * m.height)
    p = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    return p[np.isfinite(p).all(1)]


def ground_plane(p: np.ndarray, iters: int = 300, thr: float = 0.05):
    r = np.hypot(p[:, 0], p[:, 1])
    q = p[(r > 4) & (r < 20)]
    q = q[q[:, 2] < np.percentile(q[:, 2], 5) + 0.5]
    if len(q) < 100:
        return None
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = q[rng.choice(len(q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((q - a) @ n) < thr
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    g = q[best]
    c = g.mean(0)
    n = np.linalg.svd(g - c)[2][-1]
    if n[2] < 0:
        n = -n
    return n, float(abs(c @ n)), best_n / len(q)  # normal (up), height, inlier fraction


def bev(p: np.ndarray, ground_z: float, res=0.2, half=30.0):
    r = np.hypot(p[:, 0], p[:, 1])
    q = p[(r > 3) & (r < half) & (p[:, 2] > ground_z + 0.3) & (p[:, 2] < ground_z + 3.0)]
    n = int(2 * half / res)
    ij = np.floor((q[:, :2] + half) / res).astype(int)
    ij = ij[(ij >= 0).all(1) & (ij < n).all(1)]
    img = np.zeros((n, n))
    img[ij[:, 0], ij[:, 1]] = 1.0
    return img


def phase_shift(a: np.ndarray, b: np.ndarray, res=0.2):
    """Shift s (m, in x/y) with b(x) ~ a(x - s)."""
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2(a * w), np.fft.fft2(b * w)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-9
    c = np.real(np.fft.ifft2(R))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    n = a.shape[0]

    def sub(m1, m0, p1):  # parabolic sub-cell offset
        d = m1 - 2 * m0 + p1
        return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
    di = sub(c[(i - 1) % n, j], c[i, j], c[(i + 1) % n, j])
    dj = sub(c[i, (j - 1) % n], c[i, j], c[i, (j + 1) % n])
    i = i - n if i > n // 2 else i
    j = j - n if j > n // 2 else j
    i, j = i + di, j + dj
    peak = c.max() / (np.sort(c.ravel())[-20:-1].mean() + 1e-9)
    return np.array([i, j], float) * res, peak


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("--delta", type=float, default=2.29)
    ap.add_argument("--R", default="0,-1,0;1,0,0;0,0,1")
    ap.add_argument("--lidar", default="/velodyne_points")
    ap.add_argument("--gt", default="/novatel_data/inspvax")
    ap.add_argument("--tz", type=float, default=-0.28,
                    help="t_z of the yaml matrix as written (20190428 body_T_LiDAR: -0.28)")
    ap.add_argument("--gap", type=int, default=5, help="scan pair spacing (5 = ~0.5 s)")
    a = ap.parse_args()
    R = np.array([[float(x) for x in row.split(",")] for row in a.R.split(";")])
    bag = a.bag.expanduser()

    # GT (UTC -> host)
    tg, spd, az = [], [], []
    with AnyReader([bag]) as r:
        for c, _, raw in r.messages(connections=[c for c in r.connections if c.topic == a.gt]):
            m = r.deserialize(raw, c.msgtype)
            tg.append(GPS_EPOCH + m.header.gps_week * WEEK + m.header.gps_week_seconds / 1000 - LEAP + a.delta)
            spd.append(math.hypot(m.north_velocity, m.east_velocity)); az.append(m.azimuth)
    o = np.argsort(tg)
    tg, spd, az = np.array(tg)[o], np.array(spd)[o], np.array(az)[o]
    yaw_rate = -np.radians(np.gradient(np.degrees(np.unwrap(np.radians(az))), tg))

    def gt_at(t):
        return np.interp(t, tg, spd), np.interp(t, tg, yaw_rate)

    # select scans: stops (2 per stop window, spread) and straight driving pairs
    still = spd < 0.05
    want_still = set()
    i = 0
    while i < still.size:
        if still[i]:
            j = i
            while j + 1 < still.size and still[j + 1]:
                j += 1
            if tg[j] - tg[i] >= 3:
                want_still.update(np.round(np.linspace(tg[i] + 1, tg[j] - 1, 3), 1).tolist())
            i = j + 1
        else:
            i += 1

    # one pass over the LiDAR: pick scans by record time, deserialize only those
    want = sorted(want_still)
    still_idx, straight, need, cloud, hdr_t = set(), [], set(), {}, {}
    n_scans = 0
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == a.lidar]
        for k, (c, t_rec, raw) in enumerate(r.messages(connections=conns)):
            n_scans += 1
            t = t_rec / 1e9
            take = False
            if want and abs(want[0] - t) < 0.06:
                want.pop(0); still_idx.add(k); take = True
            while want and want[0] < t - 0.06:
                want.pop(0)
            if len(straight) < 80 and k % 7 == 0:
                tt = t + np.arange(a.gap + 1) * 0.1
                sp, w = gt_at(tt)
                if sp[0] > 3 and np.all(np.abs(w) < 0.02):
                    straight.append(k); need.add(k + a.gap); take = True
            if take or k in need:
                m = r.deserialize(raw, c.msgtype)
                cloud[k] = cloud_xyz(m)
                hdr_t[k] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    straight = [k for k in straight if k + a.gap in cloud]
    print(f"GT {tg.size} epochs | LiDAR {n_scans} scans | read {len(cloud)} "
          f"({len(still_idx)} at stops, {len(straight)} straight pairs)")

    # [1]
    print("\n[1] ground plane at stops (LiDAR frame) -> R n vs body up")
    hs, angs, gz = [], [], []
    for k in sorted(still_idx):
        g = ground_plane(cloud[k])
        if g is None:
            continue
        n, h, frac = g
        nb = R @ n
        ang = math.degrees(math.acos(min(1.0, nb[2])))
        hs.append(h); angs.append(ang); gz.append(-h)
        tilt_dir = math.degrees(math.atan2(nb[1], nb[0]))
        print(f"    scan {k:5d}  n_L {np.round(n, 4).tolist()}  h {h:.3f} m  inliers {frac:.0%}  "
              f"R n vs up {ang:.2f} deg (toward body {tilt_dir:+.0f} deg)")
    if hs:
        print(f"    => LiDAR height above ground: median {np.median(hs):.3f} m;  "
              f"tilt error of R: median {np.median(angs):.2f} deg")
    ground_z = -float(np.median(hs)) if hs else -1.8

    # [2]
    print(f"\n[2] motion direction while driving straight (scan k -> k+{a.gap})")
    rows = []
    for k in straight:
        s, peak = phase_shift(bev(cloud[k], ground_z), bev(cloud[k + a.gap], ground_z))
        m = -s  # vehicle motion in LiDAR frame
        dt = hdr_t[k + a.gap] - hdr_t[k]
        d_gt = float(np.mean(gt_at(np.array([hdr_t[k], hdr_t[k + a.gap]]))[0])) * dt
        if np.linalg.norm(m) < 0.5 or peak < 3:
            continue
        mb = R @ np.array([m[0], m[1], 0.0])
        rows.append((math.degrees(math.atan2(m[1], m[0])), math.degrees(math.atan2(mb[1], mb[0])),
                     np.linalg.norm(m) / d_gt))
    if rows:
        x = np.array(rows)
        print(f"    pairs used {len(x)}")
        q = lambda v: f"median {np.median(v):+.1f} deg (IQR {np.percentile(v, 25):+.1f} ~ {np.percentile(v, 75):+.1f})"  # noqa: E731
        print(f"    motion angle in LiDAR frame: {q(x[:, 0])}  (0 = +x_L)")
        print(f"    after R, in body frame:      {q(x[:, 1])}  (+90 = +y = forward)")
        print(f"    deviation from forward:      {np.median(x[:, 1]) - 90:+.2f} deg "
              f"(cell-limited resolution ~ atan(0.2 m / motion); sub-cell refined)")
        print(f"    |m| / GT distance:           median {np.median(x[:, 2]):.2f} (1 = scale ok)")
    else:
        print("    no usable pairs")

    # [3]
    print("\n[3] vertical offset t_z (not observable from yaw motion)")
    if hs:
        h = np.median(hs)
        tz = a.tz
        print(f"    LiDAR {h:.2f} m above ground. yaml t_z = {tz:+.2f}:")
        print(f"      x_IMU = R x_L + t   -> LiDAR origin at IMU z {tz:+.2f} -> IMU at {h - tz:.2f} m")
        print(f"      x_L = R x_IMU + t   -> IMU origin at LiDAR z {tz:+.2f} -> IMU at {h + tz:.2f} m")
        print("    Compare both with the platform photo / drawing.")


if __name__ == "__main__":
    main()
