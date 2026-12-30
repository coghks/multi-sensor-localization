#!/usr/bin/env python3
"""Weeks 9-10 S3 (B2): scan-to-local-map LiDAR odometry on a converted bag vs ground truth.

  python scripts/tools/lidar_odom.py BAG CONFIG --csv lo.csv --plot lo.png            # whole run
  python scripts/tools/lidar_odom.py BAG CONFIG --start 459 --duration 60 --init cv   # LiDAR only

--init gyro (B2b, default) takes the rotation prior from the gyro, cv (B2a) from the previous
increment. GT is used only for the pose/velocity at the first scan and for the evaluation.

Reported:
  drift       KITTI style: relative pose error over 100 m of path [% and deg/100 m]
              Printed as measured and after removing a constant LiDAR-to-GT mounting
              rotation (fitted yaw, pitch): a 1 deg mounting yaw alone reads as 1.7 %.
  ATE         position error after the best rigid alignment (Umeyama, no scale)
  1 s steps   LO displacement minus GT displacement in the body frame, straight driving only.
              A mounting yaw error of the LiDAR turns up sideways, a sliding ICP or a GT time /
              velocity error along the road.
  degeneracy  smallest / largest eigenvalue of the ICP translation information
  offset      LiDAR-IMU time offset from yaw increments over 1 s, gyro bias fitted per minute
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import offline, so3  # noqa: E402
from locpy.frames import FrameGraph  # noqa: E402
from locpy.lidar import cloud, deskew, evaluate, odometry  # noqa: E402

D = 180 / np.pi


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("--init", choices=["gyro", "cv"], default="gyro")
    ap.add_argument("--start", type=float, default=0.0, help="s after the first GT epoch")
    ap.add_argument("--duration", type=float, help="s (default: to the end)")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--time-offset", type=float,
                    help="added to LiDAR times [s] (default: config lidar_time_offset_s, else 0)")
    ap.add_argument("--elev", type=float,
                    help="added to every beam's elevation [deg] (default: config lidar_elev_correction_deg, else 0)")
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()

    cfg = yaml.safe_load(a.config.read_text())
    off = a.time_offset if a.time_offset is not None else float(cfg.get("lidar_time_offset_s", 0.0))
    elev = a.elev if a.elev is not None else float(cfg.get("lidar_elev_correction_deg", 0.0))
    T_bv = FrameGraph.from_config(cfg).lookup("base_link", "velo_link")
    inp = offline.load_bag(a.bag, cfg)
    ta = inp.gt_t[0] + max(a.start, 0.2)
    tb = min(inp.gt_t[-1], ta + a.duration) if a.duration else inp.gt_t[-1]

    o = odometry.OdomOptions(init=a.init, deskew=not a.no_deskew)
    lo, steps, wall = None, [], time.perf_counter()
    busy = 0.0
    for s in cloud.iter_scans(a.bag, t0=ta, t1=tb):
        t0 = time.perf_counter()
        t = deskew.scan_times(s, cfg.get("lidar_stamp", "end")) + off
        pts, keep = cloud.crop(cloud.correct_elevation(s.xyz, elev), T_bv)
        t = t[keep]
        if lo is None:
            x = offline.gt_state_at(inp, float(t.max()))
            lo = odometry.LidarOdometry(o, x.R, x.p, x.R.T @ x.v)
        elif t.max() - lo.t < 0.02:                       # duplicate / out-of-order stamp
            continue
        steps.append(lo.step(pts, t, inp.imu_t, inp.w))
        busy += time.perf_counter() - t0
        if len(steps) % 500 == 0:
            print(f"  {len(steps)} scans, {t.max() - inp.gt_t[0]:.0f} s, "
                  f"{(time.perf_counter() - wall) / len(steps) * 1e3:.0f} ms/scan", file=sys.stderr)
    if len(steps) < 12:
        print("fewer than 12 scans in the window")
        return 1

    lt = np.array([s.t for s in steps])
    lp = np.array([s.p for s in steps])
    lR = np.array([s.R for s in steps])
    m = (inp.gt_t >= lt[0]) & (inp.gt_t <= lt[-1])
    gt_t, gt_p, gt_R = inp.gt_t[m], inp.gt_p[m], inp.gt_R[m]
    ep, eR = evaluate.interp_poses(gt_t, lt, lp, lR)
    path = evaluate.path_length(gt_p)
    print(f"{a.bag}: init={a.init}, deskew={o.deskew}, time offset {off * 1e3:+.1f} ms,"
          f" elevation {elev:+.2f} deg")
    print(f"  {len(steps)} scans, {lt[0] - inp.gt_t[0]:.0f}-{lt[-1] - inp.gt_t[0]:.0f} s, path {path[-1]:.0f} m,"
          f" LO {busy / len(steps) * 1e3:.0f} ms/scan (+ reading {(time.perf_counter() - wall - busy) / len(steps) * 1e3:.0f})")
    print(f"  keyframes {sum(s.keyframe for s in steps)}, fallback to prior {sum(s.fallback for s in steps)},"
          f" scan gaps > 0.15 s: {int(np.sum(np.diff(lt) > 0.15))}")

    q = lambda x, p=(50, 90, 100): "  ".join(f"{v:7.3f}" for v in np.percentile(x, p))    # noqa: E731
    st = evaluate.straight_steps(gt_t, gt_p, gt_R, ep, eR)
    X = evaluate.mount_rotation(st) if len(st["gt"]) >= 5 else np.eye(3)
    raw = evaluate.rpe(gt_p, gt_R, ep, eR, path, 100.0)
    seg = evaluate.rpe(gt_p, gt_R, ep, eR @ X.T, path, 100.0)
    if len(seg["i"]):
        mx = so3.log(X) * D
        print(f"\n  mounting LiDAR vs GT: yaw {mx[2]:+.2f} deg, pitch {mx[1]:+.2f} deg (removed below unless 'raw')")
        print(f"  drift over 100 m ({len(seg['i'])} segments)    median      p90      max")
        print(f"    horizontal [%]   raw           {q(raw['h'])}")
        print(f"    horizontal [%]                {q(seg['h'])}")
        print(f"    vertical [%]     raw           {q(raw['v'])}")
        print(f"    vertical [%]                  {q(seg['v'])}")
        print(f"    rotation [deg/100 m]          {q(seg['rot'] * D)}")
        r = np.median(seg["rpy"], axis=0) * D
        print(f"    signed median [deg/100 m]     roll {r[0]:+.3f}  pitch {r[1]:+.3f}  yaw {r[2]:+.3f}")
    al = evaluate.align(ep, gt_p)
    e = al - gt_p
    print(f"  ATE after rigid alignment [m]   {q(np.hypot(e[:, 0], e[:, 1]))}  horizontal")
    print(f"                                  {q(np.abs(e[:, 2]))}  vertical")

    if len(st["gt"]) >= 5:
        d = st["lo"] - st["gt"]
        L = np.linalg.norm(st["gt"], axis=1)
        print(f"\n  1 s steps, straight driving ({len(L)} steps, median {np.median(L):.1f} m): LO - GT, body frame")
        print(f"    along    median {np.median(d[:, 0]) * 100:+6.1f} cm   scatter (MAD) {evaluate.mad(d[:, 0]) * 100:5.1f} cm")
        print(f"    sideways median {np.median(d[:, 1]) * 100:+6.1f} cm   scatter (MAD) {evaluate.mad(d[:, 1]) * 100:5.1f} cm")
        ang = lambda v: np.median(np.arctan2(v[:, 1], v[:, 0])) * D                       # noqa: E731
        print(f"    direction of travel in base_link: LiDAR {ang(st['lo']):+.2f} deg, GT {ang(st['gt']):+.2f} deg"
              "   (0 = straight ahead)")

    ok = [s for s in steps if s.res is not None]
    ratio = np.array([s.res.info_t_eig[0] / s.res.info_t_eig[-1] for s in ok])
    weak = np.array([s.R.T @ s.res.info_t_vec[:, 0] for s in ok])
    kind = np.argmax(np.abs(weak), axis=1)
    print("\n  ICP                           p1       p10   median")
    print(f"    eigenvalue ratio min/max {q(ratio, (1, 10, 50))}   weakest direction:"
          f" along {np.mean(kind == 0) * 100:.0f} %, sideways {np.mean(kind == 1) * 100:.0f} %, up {np.mean(kind == 2) * 100:.0f} %")
    print(f"    inlier ratio             {q([s.res.inlier_ratio for s in ok], (1, 10, 50))}")
    print(f"    residual RMS [cm]        {q([s.res.rmse * 100 for s in ok], (1, 10, 50))}")

    d_best, c_min, c0 = evaluate.time_offset(lt, lR, inp.imu_t, inp.w[:, 2])
    print(f"\n  LiDAR-IMU time offset still left: {d_best * 1e3:+.1f} ms  (RMS {c_min * D:.4f} deg per 1 s, at 0: {c0 * D:.4f})")
    parts = [evaluate.time_offset(lt[i], lR[i], inp.imu_t, inp.w[:, 2])[0] * 1e3
             for i in np.array_split(np.arange(len(lt)), 4) if len(i) > 300]
    if parts:
        print("    per quarter of the run [ms]: " + "  ".join(f"{x:+.1f}" for x in parts))

    if a.csv:
        yaw = np.arctan2(lR[:, 1, 0], lR[:, 0, 0]) * D
        quat = np.array([so3.R_to_quat(R) for R in lR])
        rows = np.c_[lt, lp, yaw, np.r_[np.nan, ratio], quat, [s.fallback for s in steps]]
        np.savetxt(a.csv, rows, delimiter=",", header="t_host,e,n,u,yaw_deg,eig_ratio,qx,qy,qz,qw,fallback",
                   comments="", fmt=["%.6f"] + ["%.6f"] * 4 + ["%.6g"] + ["%.9f"] * 4 + ["%d"])
        print("wrote", a.csv)
    if a.plot:
        plot(a.plot, inp.gt_t[0], gt_t, gt_p, al, e, seg, path, ok, ratio, a.init)
        print("wrote", a.plot)
    return 0


def plot(path, t0, gt_t, gt_p, al, e, seg, dist, ok, ratio, init):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 2, figsize=(15, 11))
    ax = ax.ravel()
    ax[0].plot(gt_p[:, 0], gt_p[:, 1], "k-", lw=2, label="ground truth")
    ax[0].plot(al[:, 0], al[:, 1], c="tab:blue", lw=1.2, label=f"LiDAR odometry ({init}), aligned")
    ax[0].plot(*gt_p[0, :2], "go", ms=7, label="start")
    ax[0].set_aspect("equal", adjustable="datalim"); ax[0].legend()
    ax[0].set_xlabel("east [m]"); ax[0].set_ylabel("north [m]"); ax[0].set_title("trajectory")
    ax[1].plot(gt_t - t0, np.hypot(e[:, 0], e[:, 1]), label="horizontal")
    ax[1].plot(gt_t - t0, e[:, 2], label="vertical (signed)")
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("error after alignment [m]")
    ax[1].set_title("position error"); ax[1].legend(); ax[1].grid(alpha=0.3)
    if len(seg["i"]):
        ax[2].plot(dist[seg["i"]], seg["h"], ".-", ms=3, label="horizontal")
        ax[2].plot(dist[seg["i"]], seg["v"], ".-", ms=3, label="vertical")
        ax[2].legend()
    ax[2].set_xlabel("segment start, distance along the path [m]"); ax[2].set_ylabel("drift over 100 m [%]")
    ax[2].set_title("where does it drift?"); ax[2].grid(alpha=0.3)
    t = np.array([s.t for s in ok]) - t0
    ax[3].semilogy(t, ratio, lw=0.7, label="eigenvalue ratio min/max")
    fb = np.array([s.fallback for s in ok])
    if fb.any():
        ax[3].plot(t[fb], ratio[fb], "rx", label="fallback to prior")
    ax[3].axhline(0.01, c="k", ls=":", lw=1, label="S1 corridor test threshold 0.01")
    ax[3].set_xlabel("t [s]"); ax[3].set_title("degeneracy of the ICP translation (low = weak)")
    ax[3].legend(loc="lower left")
    f.tight_layout()
    f.savefig(path, dpi=110)


if __name__ == "__main__":
    sys.exit(main())
