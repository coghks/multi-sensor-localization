#!/usr/bin/env python3
"""Numeric check of a converted ROS 2 bag (output of urbannav_to_rosbag2.py).

Complements `ros2 bag info` / RViz2 with numbers you can compare to predictions
written down BEFORE running (docs/validation_walkthrough.md Part E).

Usage:
    python scripts/audit/rosbag2_converted_check.py --bag ~/data/bags/urbannav_20190428_60s

Sections:
  [1] topics: count, header rate, frame_id, (header - bag time) stats, #positive
      header - bag time > 0 means "measured after it was received" -> impossible,
      i.e. a re-stamp offset (host_minus_utc_s) that is too large.
  [2] /tf_static: each transform, and base_link -> velo_link composed
      (where the LiDAR +x axis points in the vehicle frame, LiDAR height above IMU).
  [3] /gnss/time_reference: header - time_ref (= the Delta used by the converter).
  [4] IMU in base_link: mean specific force / gyro over the first --still-sec s.
  [5] u-blox fix vs ground truth (ENU, same origin as the converter's map):
      position difference at matched host time, split along-track / cross-track.
      A relative time error between the two shows up as along-track bias
      ~ speed * dt (walkthrough B2), e.g. a wrong leap second -> along/speed = 1 s.
      BLIND to Delta itself: fix and GT are both re-stamped with the same Delta.
      Delta is visible only against host-clock sensors: [1] #>0 (too large) and
      the yaw-rate cross-correlation (urbannav_imu_audit.py).
      along = bias + dt * speed fit (and medians per speed tercile): a time error
      grows with speed, an along-track position bias does not.

Smoke test (synthetic ROS 1 bag -> converter -> this script): planted values
recovered exactly; Delta +0.2 s -> /gnss/fix #>0 = all, [5] unchanged;
gps_minus_utc 17 -> /ground_truth/odom #>0 = all, [5] along/speed +1.000 s.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convert"))
from kitti_to_rosbag2 import geodetic_to_enu  # noqa: E402


def ns2s(st) -> float:
    return st.sec + st.nanosec * 1e-9


def quat_to_R(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def ypr_deg(R: np.ndarray):
    """ZYX yaw, pitch, roll [deg] (x_parent = R x_child)."""
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    pitch = math.degrees(-math.asin(max(-1.0, min(1.0, R[2, 0]))))
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    return yaw, pitch, roll


def stats_ms(x: np.ndarray) -> str:
    if x.size == 0:
        return "-"
    return (f"min {x.min()*1e3:9.1f}  med {np.median(x)*1e3:9.1f}  max {x.max()*1e3:9.1f}"
            f"  #>0 {int((x > 0).sum())}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", type=Path, required=True, help="ROS 2 bag directory")
    ap.add_argument("--csv", type=Path, help="ground_truth.csv (default: <bag>/ground_truth.csv)")
    ap.add_argument("--still-sec", type=float, default=5.0, help="[4] averaging window from start")
    ap.add_argument("--min-speed", type=float, default=2.0, help="[5] skip GT epochs slower than this [m/s]")
    a = ap.parse_args()
    bag = a.bag.expanduser()
    csv_path = (a.csv or bag / "ground_truth.csv").expanduser()

    hdr, rec, frames = {}, {}, {}
    tfs, tref, imu, fix, gt = [], [], [], [], []
    with AnyReader([bag]) as r:
        types = {c.topic: c.msgtype for c in r.connections}
        for conn, t_rec, raw in r.messages():
            topic = conn.topic
            if topic == "/camera/image":
                continue
            m = r.deserialize(raw, conn.msgtype)
            if topic == "/tf_static":
                tfs.extend(m.transforms)
                continue
            th = ns2s(m.header.stamp)
            hdr.setdefault(topic, []).append(th)
            rec.setdefault(topic, []).append(t_rec * 1e-9)
            frames.setdefault(topic, set()).add(m.header.frame_id)
            if topic == "/gnss/time_reference":
                tref.append(th - ns2s(m.time_ref))
            elif topic == "/imu/data":
                imu.append((th, m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z,
                            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
            elif topic == "/gnss/fix":
                fix.append((th, m.latitude, m.longitude, m.altitude, m.status.status))
            elif topic == "/ground_truth/odom":
                p = m.pose.pose.position
                gt.append((th, p.x, p.y, p.z))

    # [1] -------------------------------------------------------------------
    print("[1] topics  (header - bag time, ms;  #>0 = stamped after received)")
    t0 = min(min(v) for v in rec.values()) if rec else 0.0
    for topic in sorted(hdr):
        h, b = np.array(hdr[topic]), np.array(rec[topic])
        dt = np.diff(np.sort(h))
        rate = 1.0 / np.median(dt) if dt.size and np.median(dt) > 0 else float("nan")
        print(f"  {topic:24s} {types[topic]:30s} n={h.size:6d}  {rate:7.2f} Hz  "
              f"span {b.min()-t0:6.1f}..{b.max()-t0:6.1f} s  frame={sorted(frames[topic])}")
        print(f"  {'':24s} h-b: {stats_ms(h - b)}")
    print(f"  /tf_static transforms: {len(tfs)}")

    # [2] -------------------------------------------------------------------
    print("\n[2] /tf_static  (x_parent = R x_child)")
    edges = {}
    for t in tfs:
        R = quat_to_R(t.transform.rotation)
        tr = t.transform.translation
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, (tr.x, tr.y, tr.z)
        edges[t.child_frame_id] = (t.header.frame_id, M)
        y, p, rl = ypr_deg(R)
        print(f"  {t.header.frame_id:>9s} -> {t.child_frame_id:<10s} t=({tr.x:+.3f}, {tr.y:+.3f}, {tr.z:+.3f})"
              f"  yaw {y:+7.2f}  pitch {p:+6.2f}  roll {rl:+6.2f} deg")

    def chain(child: str, root: str = "base_link"):
        M, f, seen = np.eye(4), child, set()
        while f != root:
            if f not in edges or f in seen:
                return None
            seen.add(f)
            parent, E = edges[f]
            M, f = E @ M, parent
        return M

    for child in ("imu_link", "velo_link", "gnss_link", "span_link"):
        M = chain(child)
        if M is None:
            print(f"  base_link -> {child}: NOT CONNECTED")
            continue
        ax = M[:3, :3] @ np.array([1.0, 0.0, 0.0])
        print(f"  base_link -> {child:<10s} its +x in base_link = ({ax[0]:+.2f}, {ax[1]:+.2f}, {ax[2]:+.2f})"
              f"   origin z = {M[2, 3]:+.3f} m")

    # [3] -------------------------------------------------------------------
    print("\n[3] /gnss/time_reference  header - time_ref [s]")
    if tref:
        x = np.array(tref)
        print(f"  n={x.size}  min {x.min():.6f}  med {np.median(x):.6f}  max {x.max():.6f}")
    else:
        print("  (none)")

    # [4] -------------------------------------------------------------------
    print(f"\n[4] IMU expressed in base_link, first {a.still_sec:.1f} s (mean, std)")
    Mi = chain("imu_link")
    if imu and Mi is not None:
        I = np.array(imu)
        sel = I[:, 0] <= I[0, 0] + a.still_sec
        Rb = Mi[:3, :3]
        acc, gyr = (Rb @ I[sel, 1:4].T).T, (Rb @ I[sel, 4:7].T).T
        f = lambda v: "(" + ", ".join(f"{x:+.3f}" for x in v) + ")"  # noqa: E731
        print(f"  n={int(sel.sum())}  acc mean {f(acc.mean(0))}  std {f(acc.std(0))} m/s^2")
        print(f"  {'':{len(str(int(sel.sum())))+2}s}  gyr mean {f(gyr.mean(0))}  std {f(gyr.std(0))} rad/s")
    else:
        print("  (no IMU or imu_link not connected to base_link)")

    # [5] -------------------------------------------------------------------
    print("\n[5] u-blox fix vs ground truth (ENU, map origin = first GT epoch in csv)")
    if not (fix and gt and csv_path.exists()):
        print(f"  skipped (fix={len(fix)}, gt={len(gt)}, csv exists={csv_path.exists()})")
        return
    with open(csv_path) as fcsv:
        row0 = next(csv.DictReader(fcsv))
    alt_key = "alt_ell" if "alt_ell" in row0 else "alt"   # older csv: alt = MSL
    o = (float(row0["lat"]), float(row0["lon"]), float(row0[alt_key]))
    G = np.array(gt)
    G = G[np.argsort(G[:, 0])]
    F = np.array(fix)
    F = F[(F[:, 0] >= G[0, 0]) & (F[:, 0] <= G[-1, 0])]
    if F.shape[0] < 3 or G.shape[0] < 3:
        print("  too few overlapping epochs")
        return
    enu = geodetic_to_enu(F[:, 1], F[:, 2], F[:, 3], *o)          # (N, 3)
    gi = np.column_stack([np.interp(F[:, 0], G[:, 0], G[:, k]) for k in (1, 2, 3)])
    vel = np.column_stack([np.gradient(G[:, k], G[:, 0]) for k in (1, 2)])
    vi = np.column_stack([np.interp(F[:, 0], G[:, 0], vel[:, k]) for k in (0, 1)])
    spd = np.hypot(vi[:, 0], vi[:, 1])
    ok = spd >= a.min_speed
    d = enu[:, :2] - gi[:, :2]
    print(f"  overlap epochs {F.shape[0]}, moving (>= {a.min_speed} m/s) {int(ok.sum())}")
    print(f"  horizontal |d|: med {np.median(np.hypot(*d.T)):.2f} m  p90 {np.percentile(np.hypot(*d.T), 90):.2f} m"
          f"   vertical d_u med {np.median(enu[:, 2] - gi[:, 2]):+.2f} m")
    if ok.sum() >= 3:
        u = vi[ok] / spd[ok, None]
        along = (d[ok] * u).sum(1)
        cross = d[ok, 0] * (-u[:, 1]) + d[ok, 1] * u[:, 0]
        dt_eq = along / spd[ok]
        print(f"  moving: along-track med {np.median(along):+.2f} m   cross-track med {np.median(cross):+.2f} m"
              f"   along/speed med {np.median(dt_eq):+.3f} s  (speed med {np.median(spd[ok]):.1f} m/s)")
        # time shift vs position bias: along = bias + dt * speed. A pure time error scales
        # with speed; a pure along-track bias (lever arm, receiver filter) does not.
        sp = spd[ok]
        if ok.sum() >= 20 and np.ptp(sp) > 3.0:
            A = np.column_stack([np.ones_like(sp), sp])
            (b0, b1), *_ = np.linalg.lstsq(A, along, rcond=None)
            # robust check: medians in speed terciles
            q = np.percentile(sp, [33.3, 66.7])
            bins = [sp < q[0], (sp >= q[0]) & (sp < q[1]), sp >= q[1]]
            print(f"  along = {b0:+.2f} m + ({b1:+.3f} s) * speed   (LSQ over {ok.sum()} epochs, "
                  f"speed {sp.min():.1f}~{sp.max():.1f} m/s)")
            print("  along med by speed tercile: " + "   ".join(
                f"{np.median(sp[m]):4.1f} m/s -> {np.median(along[m]):+.2f} m" for m in bins))
        else:
            print("  (speed range too narrow to separate time shift from position bias)")


if __name__ == "__main__":
    main()
