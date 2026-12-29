#!/usr/bin/env python3
"""Weeks 9-10 S1: point-to-plane ICP on synthetic HDL-32E scans.

  [A] one known transform (1 m forward, 0.3 m left, yaw 3 deg, roll/pitch ~0.4 deg)
  [B] covariance honesty: Monte Carlo over noise seeds -> empirical vs predicted sigma, NEES
  [C] corridor (ground + two smooth walls): degeneracy indicator vs covariance
  [D] scan-to-scan odometry, constant-velocity guess: straight 50 m (street), circle r 20 m (plaza)

  python scripts/tools/lidar_synth_demo.py [--mc 12] [--quick]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy.lidar import icp, synth  # noqa: E402

D = 180 / np.pi
H = np.array([0.0, 0.0, 2.0])
POSE_A = (np.eye(3), np.array([20.0, 0, 0]) + H)
POSE_B = (synth.rpy(0.008, -0.006, 3 / D), np.array([21.0, 0.3, 0]) + H)
VOX = 0.5


def rel(a, b):
    return a[0].T @ b[0], a[0].T @ (b[1] - a[1])


def pair(scene, seed):
    A = synth.scan(scene, synth.static_pose(*POSE_A), seed=seed)
    B = synth.scan(scene, synth.static_pose(*POSE_B), seed=seed + 1000)
    t0 = time.perf_counter()
    r = icp.register(icp.Target.build(icp.voxel_downsample(A.xyz, VOX)),
                     icp.voxel_downsample(B.xyz, VOX))
    return r, time.perf_counter() - t0, len(A.xyz)


def fmt(v, scale, nd=2):
    return "(" + ", ".join(f"{x * scale:+.{nd}f}" for x in v) + ")"


def odometry(scene, poses, label):
    scans = [synth.scan(scene, synth.static_pose(*p), seed=k) for k, p in enumerate(poses)]
    Rw, tw = poses[0]
    Rv, tv = np.eye(3), np.zeros(3)
    tg = icp.Target.build(icp.voxel_downsample(scans[0].xyz, VOX))
    dts, worst = [], 0.0
    for k in range(1, len(scans)):
        t0 = time.perf_counter()
        r = icp.register(tg, icp.voxel_downsample(scans[k].xyz, VOX), Rv, tv)
        dts.append(time.perf_counter() - t0)
        Rv, tv = r.R, r.t
        tw, Rw = tw + Rw @ r.t, Rw @ r.R
        tg = icp.Target.build(icp.voxel_downsample(scans[k].xyz, VOX))
        dp, _ = icp.pose_error(Rw, tw, *poses[k])
        worst = max(worst, np.linalg.norm(dp))
    dp, dth = icp.pose_error(Rw, tw, *poses[-1])
    L = sum(np.linalg.norm(poses[i + 1][1] - poses[i][1]) for i in range(len(poses) - 1))
    print(f"  {label:9s} {L:6.1f} m  {np.linalg.norm(dp):6.3f} m ({100 * np.linalg.norm(dp) / L:.3f} %)"
          f"  max {worst:.3f} m  rot {np.linalg.norm(dth) * D:.3f} deg  ICP {1e3 * np.mean(dts):.0f} ms/scan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", type=int, default=12, help="Monte Carlo runs for [B]")
    ap.add_argument("--quick", action="store_true", help="skip the circle in [D]")
    a = ap.parse_args()
    street = synth.street()
    Rt, tt = rel(POSE_A, POSE_B)

    print("[A] known transform, street scene, range noise 2 cm, voxel 0.5 m")
    r, dt, n_raw = pair(street, 1)
    dp, dth = icp.pose_error(r.R, r.t, Rt, tt)
    print(f"  raw points {n_raw}, after voxel {r.n_inlier / r.inlier_ratio:.0f}, inliers {r.n_inlier}"
          f" ({100 * r.inlier_ratio:.0f} %), iterations {r.iterations}, {1e3 * dt:.0f} ms")
    print(f"  error dp {fmt(dp, 100)} cm   dtheta {fmt(dth, D, 3)} deg   residual RMS {100 * r.rmse:.1f} cm")

    print(f"\n[B] covariance honesty ({a.mc} noise seeds, same poses)")
    E, S, N = [], [], []
    for s in range(a.mc):
        r, _, _ = pair(street, 10 + s)
        e = np.r_[icp.pose_error(r.R, r.t, Rt, tt)]
        E.append(e)
        S.append(np.sqrt(np.diag(r.cov)))
        N.append(e @ np.linalg.solve(r.cov, e))
    E, S = np.array(E), np.array(S)
    sc = np.r_[[100] * 3, [D] * 3]
    print("                 dp_x    dp_y    dp_z  [cm]   dth_x   dth_y   dth_z  [deg]")
    for name, v in (("empirical std", E.std(0)), ("predicted std", S.mean(0)), ("mean error", E.mean(0))):
        print(f"  {name:13s} " + " ".join(f"{x:7.3f}" for x in v * sc))
    print(f"  NEES mean {np.mean(N):.1f} (6 if Sigma were honest)")

    print("\n[C] corridor: ground + two infinite smooth walls along x")
    for name, scene in (("street", street), ("corridor", synth.corridor())):
        r, _, _ = pair(scene, 1)
        dp, _ = icp.pose_error(r.R, r.t, Rt, tt)
        lt = r.info_t_eig
        print(f"  {name:9s} translation info eig {fmt(lt, 1, 0)}  ratio min/max {lt[0] / lt[-1]:.4f}"
              f"  weak dir {fmt(r.info_t_vec[:, 0], 1)}")
        print(f"  {'':9s} error dp {fmt(dp, 100)} cm   predicted sigma {fmt(np.sqrt(np.diag(r.cov))[:3], 100)} cm")

    print("\n[D] scan-to-scan odometry, constant-velocity initial guess")
    odometry(street, [(np.eye(3), np.array([1.0 * k, 0, 0]) + H) for k in range(50)], "straight")
    if not a.quick:
        w = 5 / 20.0
        poses = [(synth.rz(w * 0.1 * k + np.pi / 2),
                  np.array([20 * np.cos(w * 0.1 * k), 20 * np.sin(w * 0.1 * k), 2.0])) for k in range(126)]
        odometry(synth.plaza(), poses, "circle")


if __name__ == "__main__":
    main()
