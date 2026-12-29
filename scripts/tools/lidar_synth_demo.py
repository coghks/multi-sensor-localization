#!/usr/bin/env python3
"""Weeks 9-10 S1: point-to-plane ICP on synthetic HDL-32E scans.

  [A] one known transform (1 m forward, 0.3 m left, yaw 3 deg, roll/pitch ~0.4 deg)
  [B] covariance honesty: Monte Carlo over noise seeds -> empirical vs predicted sigma, NEES
  [C] corridor (ground + two smooth walls): degeneracy indicator vs covariance
  [D] scan-to-scan odometry, constant-velocity guess: straight 50 m (street), half circle r 20 m (plaza)

  python scripts/tools/lidar_synth_demo.py [--mc 12] [--quick] [--plot out.png]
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
    src = icp.voxel_downsample(B.xyz, VOX)
    r = icp.register(icp.Target.build(icp.voxel_downsample(A.xyz, VOX)), src)
    r.scans = (A.xyz, src)                                # kept for --plot
    return r, time.perf_counter() - t0, len(A.xyz)


def fmt(v, scale, nd=2):
    return "(" + ", ".join(f"{x * scale:+.{nd}f}" for x in v) + ")"


def odometry(scene, poses, label):
    scans = [synth.scan(scene, synth.static_pose(*p), seed=k) for k, p in enumerate(poses)]
    Rw, tw = poses[0]
    Rv, tv = np.eye(3), np.zeros(3)
    tg = icp.Target.build(icp.voxel_downsample(scans[0].xyz, VOX))
    dts, worst = [], 0.0
    est = [tw.copy()]
    for k in range(1, len(scans)):
        t0 = time.perf_counter()
        r = icp.register(tg, icp.voxel_downsample(scans[k].xyz, VOX), Rv, tv)
        dts.append(time.perf_counter() - t0)
        Rv, tv = r.R, r.t
        tw, Rw = tw + Rw @ r.t, Rw @ r.R
        est.append(tw.copy())
        tg = icp.Target.build(icp.voxel_downsample(scans[k].xyz, VOX))
        dp, _ = icp.pose_error(Rw, tw, *poses[k])
        worst = max(worst, np.linalg.norm(dp))
    dp, dth = icp.pose_error(Rw, tw, *poses[-1])
    L = sum(np.linalg.norm(poses[i + 1][1] - poses[i][1]) for i in range(len(poses) - 1))
    print(f"  {label:11s} {L:6.1f} m  {np.linalg.norm(dp):6.3f} m ({100 * np.linalg.norm(dp) / L:.3f} %)"
          f"  max {worst:.3f} m  rot {np.linalg.norm(dth) * D:.3f} deg  ICP {1e3 * np.mean(dts):.0f} ms/scan")
    return np.array([p[1] for p in poses]), np.array(est)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mc", type=int, default=12, help="Monte Carlo runs for [B]")
    ap.add_argument("--quick", action="store_true", help="skip the circle in [D]")
    ap.add_argument("--plot", type=Path, help="write a 2x3 figure (PNG)")
    a = ap.parse_args()
    street = synth.street()
    Rt, tt = rel(POSE_A, POSE_B)

    print("[A] known transform, street scene, range noise 2 cm, voxel 0.5 m")
    r, dt, n_raw = pair(street, 1)
    rA = r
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
    corr = {}

    print("\n[C] corridor: ground + two infinite smooth walls along x")
    for name, scene in (("street", street), ("corridor", synth.corridor())):
        r, _, _ = pair(scene, 1)
        dp, _ = icp.pose_error(r.R, r.t, Rt, tt)
        lt = r.info_t_eig
        corr[name] = (r, dp)
        print(f"  {name:9s} translation info eig {fmt(lt, 1, 0)}  ratio min/max {lt[0] / lt[-1]:.4f}"
              f"  weak dir {fmt(r.info_t_vec[:, 0], 1)}")
        print(f"  {'':9s} error dp {fmt(dp, 100)} cm   predicted sigma {fmt(np.sqrt(np.diag(r.cov))[:3], 100)} cm")

    print("\n[D] scan-to-scan odometry, constant-velocity initial guess")
    traj = {"straight": odometry(street, [(np.eye(3), np.array([1.0 * k, 0, 0]) + H)
                                          for k in range(50)], "straight")}
    if not a.quick:
        w = 5 / 20.0
        poses = [(synth.rz(w * 0.1 * k + np.pi / 2),
                  np.array([20 * np.cos(w * 0.1 * k), 20 * np.sin(w * 0.1 * k), 2.0])) for k in range(126)]
        traj["half circle"] = odometry(synth.plaza(), poses, "half circle")
    if a.plot:
        plot(a.plot, street, rA, (Rt, tt), N, corr, traj)


def plot(path, street, rA, truth, nees, corr, traj):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = plt.figure(figsize=(17, 10))
    # 1. one scan in 3D (world frame), coloured by height
    ax = f.add_subplot(2, 3, 1, projection="3d")
    A, src = rA.scans
    w = A + POSE_A[1]
    m = (np.abs(w[:, 0] - 20) < 45) & (np.abs(w[:, 1]) < 35)
    sub = np.flatnonzero(m)[::3]
    ax.scatter(w[sub, 0], w[sub, 1], w[sub, 2], c=w[sub, 2], s=0.3, cmap="viridis")
    ax.scatter(*POSE_A[1], c="r", s=30)
    ax.set_title("[A] one synthetic HDL-32E scan (street, world frame)")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_box_aspect((90, 70, 25)); ax.view_init(35, -60)

    # 2. top view before / after ICP, zoom on the building fronts
    ax = f.add_subplot(2, 3, 2)
    Rt, tt = truth
    tgt = icp.voxel_downsample(A, VOX)
    for pts, c, lab in ((tgt, "0.6", "target (scan A)"),
                        (src, "tab:red", "source B, identity guess"),
                        (src @ rA.R.T + rA.t, "tab:blue", "source B after ICP")):
        k = pts[:, 2] > -1.0                              # drop ground for readability
        ax.scatter(pts[k, 0], pts[k, 1], s=1.5 if c != "0.6" else 4, c=c, label=lab, lw=0)
    ax.set_xlim(-25, 25); ax.set_ylim(-25, 25); ax.set_aspect("equal")
    ax.set_title("[A] top view, ground removed (scan A frame)")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.legend(loc="lower left", fontsize=8, markerscale=4)

    # 3. covariance honesty: NEES vs chi2(6)
    ax = f.add_subplot(2, 3, 3)
    ax.hist(nees, bins=12, color="tab:orange", alpha=0.8, label=f"ICP NEES (mean {np.mean(nees):.1f})")
    ax.axvline(6, c="k", ls="--", label="honest mean = 6 (chi2, 6 dof)")
    ax.axvline(12.6, c="k", ls=":", label="chi2(6) 95 % = 12.6")
    ax.set_title("[B] covariance honesty over noise seeds"); ax.set_xlabel("NEES"); ax.legend(fontsize=8)

    # 4. degeneracy: translation information eigenvalues street vs corridor
    ax = f.add_subplot(2, 3, 4)
    for i, (name, (r, dp)) in enumerate(corr.items()):
        ax.bar(np.arange(3) + 0.38 * i, r.info_t_eig, width=0.36, label=name)
        sig = np.sqrt(np.diag(r.cov))[:3]
        ax.text(0.02, 0.95 - 0.1 * i, f"{name}: |x err| {abs(dp[0]) * 100:.1f} cm, "
                f"claimed sigma_x {sig[0] * 100:.2f} cm", transform=ax.transAxes, fontsize=9)
    ax.set_yscale("log"); ax.set_xticks(np.arange(3) + 0.19, ["weakest", "middle", "strongest"])
    ax.set_ylabel("translation information eigenvalue"); ax.legend(loc="lower right")
    ax.set_title("[C] degeneracy shows in the eigenvalues, not in sigma")

    # 5. trajectories (circle if present, else straight)
    ax = f.add_subplot(2, 3, 5)
    for name, (gt, est) in traj.items():
        if name == "half circle" or len(traj) == 1:
            ex = gt + 20 * (est - gt)
            ax.plot(gt[:, 0], gt[:, 1], "k-", lw=2, label=f"{name} truth")
            ax.plot(ex[:, 0], ex[:, 1], "tab:blue", lw=1, label="scan-to-scan, error x20")
    ax.set_aspect("equal"); ax.legend(fontsize=8)
    ax.set_title("[D] trajectory, top view (error exaggerated x20)"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    # 6. position error vs travelled distance
    ax = f.add_subplot(2, 3, 6)
    for name, (gt, est) in traj.items():
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gt, axis=0), axis=1))]
        ax.plot(dist, 100 * np.linalg.norm(est - gt, axis=1), label=name)
    ax.set_xlabel("travelled distance [m]"); ax.set_ylabel("position error [cm]")
    ax.set_title("[D] scan-to-scan drift"); ax.legend(); ax.grid(alpha=0.3)

    f.tight_layout()
    f.savefig(path, dpi=110)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
