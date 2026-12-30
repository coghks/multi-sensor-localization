#!/usr/bin/env python3
"""Weeks 9-10 S4: LiDAR mounting yaw against the IMU, and ground-truth position steps.

  python scripts/tools/lidar_mounting.py BAG CONFIG lo.csv --plot mount.png      # lo.csv from lidar_odom.py --csv

[1] yaw  LiDAR-IMU from LO poses + accelerometer (no ground truth), GT-IMU the same way.
         Their difference must agree with LiDAR-GT from the direction of the displacements.
[2] GT   places where LO - GT changes fastest within 5 s, next to the same change of
         (integral of GT velocity) - (GT position). Both equal: the ground truth corrected itself.
[3] drift over 100 m with and without the segments that contain such a GT step.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import offline, so3  # noqa: E402
from locpy.lidar import evaluate, mounting  # noqa: E402

D = 180 / np.pi


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("lo", type=Path, help="CSV of lidar_odom.py (with qx..qw)")
    ap.add_argument("--gt-step", type=float, default=0.3, help="a GT step is |change| over 5 s above this [m]")
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()

    inp = offline.load_bag(a.bag, yaml.safe_load(a.config.read_text()))
    d = np.genfromtxt(a.lo, delimiter=",", names=True)
    if "qx" not in d.dtype.names:
        sys.exit(f"{a.lo} has no qx..qw: rerun lidar_odom.py --csv with the current code")
    lt = d["t_host"]
    lp = np.stack([d[c] for c in "enu"], 1)
    lR = np.array([so3.quat_to_R(q) for q in np.stack([d[c] for c in ("qx", "qy", "qz", "qw")], 1)])
    m = (inp.gt_t >= lt[0]) & (inp.gt_t <= lt[-1])
    gt_t, gt_p, gt_v, gt_R = inp.gt_t[m], inp.gt_p[m], inp.gt_v[m], inp.gt_R[m]
    ep, eR = evaluate.interp_poses(gt_t, lt, lp, lR)

    print(f"{a.bag}: {lt[-1] - lt[0]:.0f} s")
    print("\n[1] mounting yaw [deg]          whole run   +-      quarters")
    res = {}
    n1 = np.arange(0, len(lt), 10)
    for name, t, p, R in (("LiDAR - IMU (no GT)", lt[n1], lp[n1], lR[n1]), ("GT - IMU", gt_t, gt_p, gt_R)):
        r = mounting.imu_yaw(t, p, R, inp.imu_t, inp.w, inp.f)
        qs = [mounting.imu_yaw(t[i], p[i], R[i], inp.imu_t, inp.w, inp.f)["yaw"] * D
              for i in np.array_split(np.arange(len(t)), 4)]
        res[name[:2]] = r["yaw"] * D
        print(f"    {name:<24}   {r['yaw'] * D:+7.2f}  {r['std'] * D:5.2f}   " + "  ".join(f"{q:+.2f}" for q in qs)
              + f"    lever x, y {r['lever'][0]:+.2f}, {r['lever'][1]:+.2f} m")
    st = evaluate.straight_steps(gt_t, gt_p, gt_R, ep, eR)
    X = evaluate.mount_rotation(st)
    print(f"    LiDAR - GT, difference of the two       {res['Li'] - res['GT']:+.2f}")
    print(f"    LiDAR - GT, displacement direction      {so3.log(X)[2] * D:+.2f}")
    ang = lambda v: np.median(np.arctan2(v[:, 1], v[:, 0])) * D                           # noqa: E731
    print(f"    direction of travel in the LiDAR frame  {ang(st['lo']):+.2f}"
          f"  -> in the IMU frame {ang(st['lo']) + res['Li']:+.2f}  (0 = IMU x axis points straight ahead)")

    al = evaluate.align(ep, gt_p)
    g = mounting.gt_steps(gt_t, gt_p, gt_v, al)
    print("\n[2] largest changes within 5 s [m]     LO - GT           GT velocity - GT position     GT speed")
    print("       t [s]                        horiz.   vertical      horiz.   vertical             [m/s]")
    left = np.linalg.norm(g["lo"], axis=1)
    for _ in range(6):
        k = int(np.argmax(left))
        if left[k] < 0:
            break
        i, j = g["i"][k], g["j"][k]
        L, V = g["lo"][k], g["vel"][k]
        sp = np.linalg.norm(gt_v[i:j + 1, :2], axis=1)
        print(f"    {gt_t[i] - inp.gt_t[0]:6.0f}-{gt_t[j] - inp.gt_t[0]:<6.0f}                 {np.hypot(*L[:2]):6.2f}   {L[2]:+7.2f}"
              f"      {np.hypot(*V[:2]):6.2f}   {V[2]:+7.2f}          {sp.min():4.1f}-{sp.max():.1f}")
        left[np.abs(g["i"] - i) < 8] = -1
    if min(np.std(g["lo"][:, 2]), np.std(g["vel"][:, 2])) > 1e-3:
        c = np.corrcoef(g["lo"][:, 2], g["vel"][:, 2])[0, 1]
        print(f"    vertical, all windows: correlation {c:+.2f}   (1 = LO - GT changes only where GT disagrees with itself)")

    path = evaluate.path_length(gt_p)
    seg = evaluate.rpe(gt_p, gt_R, ep, eR @ X.T, path, 100.0)
    one = np.r_[False, np.linalg.norm(np.diff(g["vi"] - gt_p, axis=0), axis=1) > a.gt_step]
    cum = np.cumsum(one)
    end = np.searchsorted(path, path[seg["i"]] + 100.0)
    ok = cum[end] == cum[seg["i"]]
    print(f"\n[3] drift over 100 m, median / p90 / max [%]; GT steps > {a.gt_step} m between two epochs: {int(one.sum())}")
    for name, s in (("all segments", np.ones(len(ok), bool)), ("without GT steps", ok)):
        if s.any():
            f = lambda x: " / ".join(f"{v:.2f}" for v in np.percentile(x[s], (50, 90, 100)))    # noqa: E731,B023
            print(f"    {name:<18} n {s.sum():4d}   horizontal {f(seg['h'])}   vertical {f(seg['v'])}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
        t = gt_t - inp.gt_t[0]
        ax[0].plot(t, (al - gt_p)[:, 2], label="LiDAR odometry - GT position")
        ax[0].plot(t, (g["vi"] - gt_p)[:, 2], label="integral of GT velocity - GT position (GT alone)")
        ax[0].set_ylabel("vertical [m]"); ax[0].set_title("a step in both curves = the ground truth moved")
        ax[1].plot(t[g["i"]], g["lo"][:, 2], label="LiDAR odometry - GT position")
        ax[1].plot(t[g["i"]], g["vel"][:, 2], label="integral of GT velocity - GT position (GT alone)")
        ax[1].set_ylabel("vertical change within 5 s [m]"); ax[1].set_xlabel("t [s]")
        for x in ax:
            x.legend(); x.grid(alpha=0.3)
        f.tight_layout(); f.savefig(a.plot, dpi=110)
        print("wrote", a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
