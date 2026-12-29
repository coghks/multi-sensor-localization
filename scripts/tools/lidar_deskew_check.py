#!/usr/bin/env python3
"""Weeks 9-10 S2b: does deskew help on real scans? + LiDAR-IMU time offset.

For scan pairs (k, k+gap) in a window, gap = 10 (1 s). Neighbouring scans are useless
here: at steady speed both are distorted the same way and match each other anyway (S2b
finding). After 1 s of turning the same wall is seen under another bearing.
  prior   base_link motion k -> k+gap, chained from the IMU gyro + GT velocity per 0.1 s
  ICP     scan k+gap -> scan k, started at the prior, for three point sets:
            raw   no motion compensation
            rot   gyro rotation only
            full  gyro rotation + GT body velocity (what B3 will do with the ESKF velocity)
  report  residual RMS, inlier ratio and |ICP - prior| per variant, split turning / straight.
          Better deskew -> lower residual and ICP closer to the (independent) IMU+GT prior.
Time offset: yaw increment of each pair from ICP (full) vs the gyro integrated over the
same interval shifted by d, gyro bias fitted for every d; the d with the lowest RMS is the
LiDAR stamp error (0 if the config's lidar_stamp start/end is right).

  python scripts/tools/lidar_deskew_check.py ~/data/bags/urbannav_mu1 config/urbannav_mu1.yaml --plot mu1_deskew.png
  python scripts/tools/lidar_deskew_check.py ~/data/bags/urbannav_20190428 config/urbannav_20190428.yaml [--start 300 --duration 30]

--start: seconds after the first GT epoch; default = the 30 s window with the most turning.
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
from locpy.lidar import cloud, deskew, icp  # noqa: E402

D = 180 / np.pi
VARIANTS = ("raw", "rot", "full")


def pick_window(inp, duration):
    """Start (s after first GT) of the window with the largest mean |yaw rate| while moving."""
    t = inp.imu_t
    speed = np.linalg.norm(offline.interp_rows(t, inp.gt_t, inp.gt_v), axis=1)
    score = np.abs(inp.w[:, 2]) * (speed > 3.0)
    c = np.r_[0, np.cumsum(score * np.r_[0, np.diff(t)])]
    starts = np.arange(inp.gt_t[0] + 5, inp.gt_t[-1] - duration - 5, 1.0)
    gain = np.interp(starts + duration, t, c[1:]) - np.interp(starts, t, c[1:])
    return float(starts[np.argmax(gain)] - inp.gt_t[0])


def body_velocity(inp, t):
    x = offline.gt_state_at(inp, t)
    return x.R.T @ x.v, x


def gyro_yaw(inp, a, b):
    """Integral of base-frame w_z over [a, b] (vectorised)."""
    c = np.r_[0, np.cumsum(0.5 * (inp.w[1:, 2] + inp.w[:-1, 2]) * np.diff(inp.imu_t))]
    return np.interp(b, inp.imu_t, c) - np.interp(a, inp.imu_t, c)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("--start", type=float, help="s after the first GT epoch (default: most turning)")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--gap", type=int, default=10, help="pair distance in scans")
    ap.add_argument("--stride", type=int, default=2, help="every n-th scan starts a pair")
    ap.add_argument("--voxel", type=float, default=0.5)
    ap.add_argument("--offset-range", type=float, default=0.2, help="+- search range [s]")
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()

    cfg = yaml.safe_load(a.config.read_text())
    stamp_pos = cfg.get("lidar_stamp", "end")
    T_bv = FrameGraph.from_config(cfg).lookup("base_link", "velo_link")
    t_load = time.perf_counter()
    inp = offline.load_bag(a.bag, cfg)
    start = a.start if a.start is not None else pick_window(inp, a.duration)
    ta = inp.gt_t[0] + start
    tb = ta + a.duration
    print(f"{a.bag}: lidar_stamp={stamp_pos}, window {start:.0f}-{start + a.duration:.0f} s after first GT"
          f"{'' if a.start is not None else ' (auto: most turning)'}")

    scans = []
    for s in cloud.iter_scans(a.bag, t0=ta, t1=tb):
        tt = deskew.scan_times(s, stamp_pos)
        pts, keep = cloud.crop(s.xyz, T_bv)
        tt = tt[keep]
        t_ref = float(tt.max())
        v_b, _ = body_velocity(inp, t_ref)
        sets = {"raw": pts}
        for name, v in (("rot", np.zeros(3)), ("full", v_b)):
            m = deskew.Motion(t_ref, tt.min(), t_ref, inp.imu_t, inp.w, v)
            sets[name] = deskew.deskew(pts, tt, m)
        scans.append(dict(t=t_ref, v_b=v_b, span=t_ref - tt.min(),
                          vox={k: icp.voxel_downsample(p, a.voxel) for k, p in sets.items()},
                          full=sets["full"], raw=pts))
    print(f"  {len(scans)} scans read + deskewed in {time.perf_counter() - t_load:.0f} s"
          f" (scan span {np.median([s['span'] for s in scans]) * 1e3:.1f} ms)")

    # increments between neighbouring scans, chained into the prior
    inc = []
    for s0, s1 in zip(scans[:-1], scans[1:]):
        R, p = deskew.Motion(s0["t"], s0["t"], s1["t"], inp.imu_t, inp.w,
                             0.5 * (s0["v_b"] + s1["v_b"])).at(np.array([s1["t"]]))
        inc.append((R[0], p[0]))
    rows = []
    t_icp = time.perf_counter()
    for k in range(0, len(scans) - a.gap, a.stride):
        s0, s1 = scans[k], scans[k + a.gap]
        if s1["t"] - s0["t"] > 0.1 * a.gap + 0.05:            # dropped scans
            continue
        Rp, tp = np.eye(3), np.zeros(3)
        for R, p in inc[k:k + a.gap]:
            tp, Rp = tp + Rp @ p, Rp @ R
        row = dict(k=k, t=s0["t"], dt=s1["t"] - s0["t"], speed=np.linalg.norm(s0["v_b"]),
                   yaw_rate=gyro_yaw(inp, s0["t"], s1["t"]) / (s1["t"] - s0["t"]))
        for v in VARIANTS:
            r = icp.register(icp.Target.build(s0["vox"][v]), s1["vox"][v], Rp, tp)
            dp, dth = icp.pose_error(r.R, r.t, Rp, tp)
            row[v] = dict(rmse=r.rmse, inl=r.inlier_ratio, dp=np.linalg.norm(dp),
                          dth=np.linalg.norm(dth), yaw=so3.log(r.R)[2], R=r.R, t=r.t)
        rows.append(row)
    n = len(rows)
    print(f"  {n} pairs, ICP {(time.perf_counter() - t_icp) / (3 * max(n, 1)) * 1e3:.0f} ms each\n")

    yr = np.abs([r["yaw_rate"] for r in rows]) * D
    sp = np.array([r["speed"] for r in rows])
    groups = (("all", np.ones(n, bool)), ("turning >5 deg/s", yr > 5),
              ("straight <1 deg/s, >5 m/s", (yr < 1) & (sp > 5)), ("standing <0.5 m/s", sp < 0.5))
    print("  median over pairs        n    resid RMS [cm]        inliers [%]        |ICP-prior| [cm]      |ICP-prior| [deg]")
    print("                                raw   rot  full     raw  rot  full      raw   rot  full       raw   rot  full")
    for name, m in groups:
        if not m.any():
            continue
        cell = lambda key, sc, f: "".join(f"{np.median([r[v][key] for r, mm in zip(rows, m) if mm]) * sc:{f}}"  # noqa: E731
                                          for v in VARIANTS)
        print(f"  {name:24s} {m.sum():4d}  {cell('rmse', 100, '6.2f')}  {cell('inl', 100, '5.0f')}"
              f"   {cell('dp', 100, '6.1f')}  {cell('dth', D, '6.3f')}")

    # ------------------------------------------------ LiDAR - IMU time offset
    t0s = np.array([r["t"] for r in rows])
    t1s = t0s + np.array([r["dt"] for r in rows])
    yaw = np.array([r["full"]["yaw"] for r in rows])
    ds = np.arange(-a.offset_range, a.offset_range + 1e-9, 0.002)
    dT = t1s - t0s

    def fit(d):
        e = yaw - gyro_yaw(inp, t0s + d, t1s + d)
        bias = e @ dT / (dT @ dT)                    # constant gyro bias, least squares
        return np.sqrt(np.mean((e - bias * dT) ** 2)), bias

    cost, bias = np.array([fit(d) for d in ds]).T
    i = int(np.argmin(cost))
    d_best = ds[i]
    if 0 < i < len(ds) - 1:                      # parabola through the minimum
        y0, y1, y2 = cost[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            d_best += 0.5 * (y0 - y2) / den * (ds[1] - ds[0])
    print(f"\n  LiDAR-IMU time offset (yaw increments, {n} pairs): best d = {d_best * 1e3:+.1f} ms"
          f"  (RMS {cost[i] * D:.4f} deg/pair; at d=0: {cost[np.argmin(np.abs(ds))] * D:.4f};"
          f" gyro z bias {-bias[i]:+.4f} rad/s)")
    print("  d > 0: the gyro matches the LiDAR yaw best when shifted later -> the LiDAR stamps are"
          " early by d (true scan end = config stamp + d)")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(1, 3, figsize=(18, 5))
        tt = t0s - inp.gt_t[0]
        for v, c in zip(VARIANTS, ("tab:red", "tab:orange", "tab:blue")):
            ax[0].plot(tt, [r[v]["rmse"] * 100 for r in rows], c=c, lw=1, label=v)
        ax2 = ax[0].twinx()
        ax2.plot(tt, yr, c="0.6", lw=0.8)
        ax2.set_ylabel("|yaw rate| [deg/s] (grey)")
        ax[0].set_xlabel("t after first GT [s]"); ax[0].set_ylabel("ICP residual RMS [cm]")
        ax[0].set_title("residual per pair: raw / rot / full deskew"); ax[0].legend(loc="upper left")
        ax[1].plot(ds * 1e3, cost * D, "k-")
        ax[1].axvline(d_best * 1e3, c="tab:blue", ls="--", label=f"min {d_best * 1e3:+.1f} ms")
        ax[1].axvline(0, c="0.5", lw=0.5)
        ax[1].set_xlabel("shift d [ms]"); ax[1].set_ylabel("RMS(ICP yaw - gyro yaw) [deg/pair]")
        ax[1].set_title("LiDAR-IMU time offset"); ax[1].legend()
        k = int(np.argmax(yr * (sp > 3))) if (sp > 3).any() else n // 2
        s0, s1 = scans[rows[k]["k"]], scans[rows[k]["k"] + a.gap]
        for key, c, lab in (("raw", "tab:red", "raw"), ("full", "tab:blue", "deskewed")):
            r = rows[k]["full" if key == "full" else "raw"]
            p = s1[key] @ r["R"].T + r["t"]
            m = (np.abs(p[:, 2]) < 3) & (np.linalg.norm(p[:, :2], axis=1) < 40) & (p[:, 2] > -1.2)
            ax[2].scatter(p[m, 0], p[m, 1], s=1.0, c=c, label=f"scan k+{a.gap} {lab}, after ICP", lw=0)
        q0 = s0["full"]
        m = (np.linalg.norm(q0[:, :2], axis=1) < 40) & (q0[:, 2] > -1.2) & (q0[:, 2] < 3)
        ax[2].scatter(q0[m, 0], q0[m, 1], s=1.0, c="0.3", label="scan k (deskewed)", lw=0)
        ax[2].set_xlim(-40, 40); ax[2].set_ylim(-40, 40)
        ax[2].set_aspect("equal"); ax[2].legend(markerscale=15, fontsize=8, loc="upper right")
        ax[2].set_title(f"pair at t={tt[k]:.1f} s, yaw rate {yr[k]:.1f} deg/s, {sp[k]:.1f} m/s")
        f.tight_layout()
        f.savefig(a.plot, dpi=110)
        print("\nwrote", a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
