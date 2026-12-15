#!/usr/bin/env python3
"""Check ESKF inputs after preprocessing (src/locpy/preprocess.py).

    python scripts/tools/preprocess_check.py ~/data/bags/urbannav_mu1 config/urbannav_mu1.yaml

1. IMU in base_link during stops (ground_truth.csv speed < 0.05 m/s for >= 3 s):
   mean specific force (expect ~ +9.79 on z), mean gyro (bias), tilt from f_x, f_y.
2. GNSS NavSatFix -> ENU at the ground-truth map origin, compared with ground truth
   interpolated at the GNSS stamp (horizontal / vertical error). The 0.86 m antenna
   lever arm (MU1) is NOT applied: it is far below the GNSS error here.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy.frames import FrameGraph  # noqa: E402
from locpy.preprocess import LocalENU, imu_to_base  # noqa: E402


def ns(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("--min-stop-s", type=float, default=3.0)
    a = ap.parse_args()
    bag = Path(a.bag).expanduser()
    R_bi = FrameGraph.from_config(a.config).lookup("base_link", "imu_link")[:3, :3]
    gt = pd.read_csv(bag / "ground_truth.csv")

    imu_t, gyro, acc, fix = [], [], [], []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic in ("/imu/data", "/gnss/fix")]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/imu/data":
                imu_t.append(ns(m.header))
                gyro.append((m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
                acc.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
            else:
                fix.append((ns(m.header), m.latitude, m.longitude, m.altitude))
    imu_t = np.array(imu_t) / 1e9
    w_b, f_b = imu_to_base(R_bi, np.array(gyro), np.array(acc))

    # ---- 1. stops ----
    t_gt = gt["t_host"].to_numpy()
    speed = np.hypot(gt["ve"], gt["vn"]).to_numpy()
    still = speed < 0.05
    edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(int), [0]])))
    print(f"R_base_imu:\n{R_bi.round(3)}")
    print(f"stops (GT speed < 0.05 m/s, >= {a.min_stop_s:.0f} s), IMU in base_link (FLU):")
    print(f"  {'t0 [s]':>7s} {'len':>5s} | {'f_x':>7s} {'f_y':>7s} {'f_z':>7s} {'|f|':>7s} |"
          f" {'w_x':>8s} {'w_y':>8s} {'w_z':>8s} | {'pitch':>6s} {'roll':>6s} [deg]")
    t0 = t_gt[0]
    for s, e in zip(edges[::2], edges[1::2]):
        lo, hi = t_gt[s], t_gt[e - 1]
        if hi - lo < a.min_stop_s:
            continue
        k = (imu_t >= lo) & (imu_t <= hi)
        if not k.any():
            continue
        f, w = f_b[k].mean(0), w_b[k].mean(0)
        g = np.linalg.norm(f)
        # f = R_wb^T (0, 0, g): pitch about +y (left), REP-103: + = nose DOWN; roll + = left side UP
        pitch = np.degrees(np.arcsin(-f[0] / g))
        roll = np.degrees(np.arctan2(f[1], f[2]))
        print(f"  {lo - t0:7.1f} {hi - lo:5.0f} | {f[0]:7.3f} {f[1]:7.3f} {f[2]:7.3f} {g:7.3f} |"
              f" {w[0]:8.4f} {w[1]:8.4f} {w[2]:8.4f} | {pitch:6.2f} {roll:6.2f}")

    # ---- 2. GNSS ENU vs GT ----
    enu = LocalENU(gt["lat"].iloc[0], gt["lon"].iloc[0], gt["alt_ell"].iloc[0])
    fx = np.array(fix)
    p = enu.to_enu(fx[:, 1], fx[:, 2], fx[:, 3])
    tf = fx[:, 0] / 1e9
    inside = (tf >= t_gt[0]) & (tf <= t_gt[-1])
    ref = np.stack([np.interp(tf[inside], t_gt, gt[c].to_numpy()) for c in ("e", "n", "u")], 1)
    d = p[inside] - ref
    h, v = np.hypot(d[:, 0], d[:, 1]), d[:, 2]
    print(f"GNSS ENU vs GT ({inside.sum()} fixes, origin = first GT epoch):")
    print(f"  horizontal median {np.median(h):.2f} / p90 {np.percentile(h, 90):.2f} / max {h.max():.1f} m;"
          f" vertical median {np.median(v):+.2f} m (p10 {np.percentile(v, 10):+.1f}, p90 {np.percentile(v, 90):+.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
