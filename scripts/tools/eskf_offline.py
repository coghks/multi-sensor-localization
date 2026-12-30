#!/usr/bin/env python3
"""Run the Python ESKF (IMU + GNSS) offline on a converted UrbanNav bag, compare with GT.

    python scripts/tools/eskf_offline.py ~/data/bags/urbannav_20190428 config/urbannav_20190428.yaml
    python scripts/tools/eskf_offline.py ... --static-init 20 --window 282 371 --plot out.png

Initial pose/velocity = ground truth at --start (biases 0, or gyro bias from the first
--static-init seconds of standstill). GNSS R = NavSatFix covariance with floors
(--sigma-h-min, --sigma-v-min). Fixes with NIS > 16.27 (chi2 3 dof, 99.9 %) are rejected
unless --no-gate. --window a b also reports errors inside that GT time window (seconds
after the first GT epoch), e.g. 20190428 RTK-fixed segment 282 371 (audit 3.5.1).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import eskf, faults, offline  # noqa: E402


def line(name, s, unit):
    return f"  {name:18s} median {s[0]:6.2f}  p90 {s[1]:6.2f}  max {s[2]:7.2f} {unit}"


def report(title, ev):
    print(f"{title} ({ev['n']} samples at 10 Hz, {ev['gnss_n']} GNSS fixes)")
    print(line("ESKF horizontal", ev["h"], "m"))
    print(line("GNSS horizontal", ev["gnss_h"], "m"))
    print(line("ESKF vertical", ev["v"], "m"))
    print(line("ESKF yaw", ev["yaw_deg"], "deg"))
    print(f"  inside 3 sigma: horizontal {ev['h_in3sig'] * 100:.1f} %, yaw {ev['yaw_in3sig'] * 100:.1f} %")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--static-init", type=float, default=0.0)
    ap.add_argument("--window", type=float, nargs=2)
    ap.add_argument("--sigma-h-min", type=float, default=2.0)
    ap.add_argument("--sigma-v-min", type=float, default=10.0)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--acc-n", type=float, default=0.05)
    ap.add_argument("--gyr-n", type=float, default=3e-3)
    ap.add_argument("--acc-w", type=float, default=1e-3)
    ap.add_argument("--gyr-w", type=float, default=1e-4)
    ap.add_argument("--nhc", type=float, default=0.0, metavar="SIGMA",
                    help="non-holonomic constraint: body lateral/vertical velocity = 0 "
                         "with this sigma [m/s] at 10 Hz (0 = off)")
    ap.add_argument("--nhc-min-speed", type=float, default=2.0)
    ap.add_argument("--nhc-yaw", type=float, default=0.0, metavar="DEG",
                    help="direction of straight driving in base_link")
    ap.add_argument("--gnss-scale", type=float, default=1.0, help="multiplies the GNSS sigmas")
    ap.add_argument("--lidar-odom", type=Path, metavar="CSV",
                    help="fuse the LiDAR odometry of lidar_odom.py --csv (or the C++ node)")
    ap.add_argument("--b4", action="store_true", help="fault handling (locpy.faults.B4)")
    ap.add_argument("--max-reject", type=int, default=5,
                    help="consecutive gated-out fixes before forcing re-acquisition (0 = never)")
    ap.add_argument("--zupt", type=float, default=0.0, metavar="SIGMA",
                    help="ZUPT (velocity = 0) + ZARU (gyro bias = mean gyro) while the IMU "
                         "standstill detector fires; sigma [m/s], 0 = off")
    ap.add_argument("--static-gyro", type=float, default=0.01, help="detector |mean w| [rad/s]")
    ap.add_argument("--static-acc", type=float, default=None,
                    help="detector std|f| [m/s^2] (default: config eskf.static_acc_std, else 0.08)")
    ap.add_argument("--static-report", action="store_true",
                    help="print detector features while GT says still vs moving, then exit")
    ap.add_argument("--outage", type=float, nargs=2, metavar=("A", "B"),
                    help="drop GNSS between A and B s after first GT (drift test)")
    ap.add_argument("--zoom", type=float, nargs=2, metavar=("A", "B"),
                    help="extra figure <plot>_zoom.png for A..B s after first GT")
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--csv", type=Path, help="write the 10 Hz trajectory")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.static_acc is None:
        a.static_acc = float(cfg.get("eskf", {}).get("static_acc_std", 0.08))
    t = time.time()
    inp = offline.load_bag(a.bag, cfg)
    print(f"loaded {len(inp.imu_t)} IMU, {len(inp.gnss_t)} GNSS, {len(inp.gt_t)} GT "
          f"in {time.time() - t:.1f} s; g = {inp.g:.4f}, lever (base_link) = {inp.lever}")
    if a.static_report:
        wn, fs = offline.static_features(inp.imu_t, inp.w, inp.f)
        sp = np.hypot(np.interp(inp.imu_t, inp.gt_t, inp.gt_v[:, 0]),
                      np.interp(inp.imu_t, inp.gt_t, inp.gt_v[:, 1]))
        ok = ~np.isnan(fs) & (inp.imu_t >= inp.gt_t[0]) & (inp.imu_t <= inp.gt_t[-1])
        t0g = inp.gt_t[0]
        print("GT stops (speed < 0.05 m/s, >= 2 s): " + ", ".join(
            f"{s - t0g:.0f}~{e - t0g:.0f}" for s, e in offline.intervals(inp.imu_t, ok & (sp < 0.05))))
        for name, m in (("GT still  (< 0.05 m/s)", ok & (sp < 0.05)),
                        ("GT slow   (0.05-1 m/s)", ok & (sp >= 0.05) & (sp < 1)),
                        ("GT moving (> 1 m/s)", ok & (sp >= 1))):
            if m.any():
                q = [5, 50, 95, 99]
                print(f"  {name:24s} n={m.sum():6d}  |mean w| p{q} = "
                      f"{np.round(np.percentile(wn[m], q), 4)}  std|f| p{q} = "
                      f"{np.round(np.percentile(fs[m], q), 3)}")
        moving = ok & (sp >= 1)
        still = ok & (sp < 0.05)
        print(f"  detector (|mean w| < {a.static_gyro}) by std|f| threshold: "
              "share of GT-still detected / share of GT-moving (> 1 m/s) falsely detected")
        for thr in (0.08, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25):
            det = (wn < a.static_gyro) & (fs < thr)
            print(f"    {thr:.2f}: still {det[still].mean() * 100:5.1f} %   "
                  f"moving {det[moving].mean() * 100:6.3f} %  ({det[moving].sum()} samples)")
        return 0
    o = offline.Options(start=a.start, duration=a.duration, static_init=a.static_init,
                        sigma_h_min=a.sigma_h_min, sigma_v_min=a.sigma_v_min,
                        gate=0.0 if a.no_gate else offline.CHI2_3_999,
                        noise=eskf.NoiseParams(a.acc_n, a.gyr_n, a.acc_w, a.gyr_w),
                        nhc_sigma=a.nhc, nhc_min_speed=a.nhc_min_speed,
                        max_reject=a.max_reject, zupt_sigma=a.zupt,
                        static_gyro_thr=a.static_gyro, static_acc_std_thr=a.static_acc,
                        nhc_yaw=np.radians(a.nhc_yaw), gnss_scale=a.gnss_scale,
                        outage=tuple(a.outage) if a.outage else None, **(faults.B4 if a.b4 else {}))
    lo = offline.load_lidar_odom(a.lidar_odom, cfg) if a.lidar_odom else None
    t = time.time()
    r = offline.run(inp, o, lo)
    used = r["gnss_used"]
    print(f"ran {r['t'][-1] - r['t0']:.0f} s of data in {time.time() - t:.1f} s; "
          f"GNSS used {used.sum()} / rejected {(~used).sum()} "
          f"(re-acquired {r['n_reacquire']}), "
          f"NIS mean (used) {r['gnss_nis'][used].mean():.2f}  (3 if R and P are honest)")
    if lo is not None:
        u = r["lo_used"]
        print(f"LiDAR used {u.sum()} / rejected {(~u).sum()}, weak {r['lo_weak'].sum()}, "
              f"GNSS jumps {r['n_jump']}")
    if a.zupt > 0:
        iv = offline.intervals(inp.imu_t, r["static"])
        t0g = inp.gt_t[0]
        print(f"standstill detected ({len(iv)} intervals >= 2 s, t since first GT): " +
              ", ".join(f"{s - t0g:.0f}~{e - t0g:.0f}" for s, e in iv))
    print(f"initial gyro bias {r['x0'].bg.round(5)} rad/s")
    print(f"final   ba {r['ba'][-1].round(3)} m/s^2 (sigma {r['sig'][-1, 9:12].round(3)})")
    print(f"final   bg {r['bg'][-1].round(5)} rad/s (sigma {r['sig'][-1, 12:15].round(5)})\n")
    ev = offline.evaluate(inp, r)
    report("whole run", ev)
    if a.window:
        print()
        report(f"window {a.window[0]:.0f}-{a.window[1]:.0f} s", offline.evaluate(inp, r, a.window))
    if a.outage:
        print()
        report(f"GNSS outage {a.outage[0]:.0f}-{a.outage[1]:.0f} s (dropped)",
               offline.evaluate(inp, r, a.outage))

    if a.csv:
        import pandas as pd
        pd.DataFrame({"t_host": r["t"], "e": r["p"][:, 0], "n": r["p"][:, 1], "u": r["p"][:, 2],
                      "ve": r["v"][:, 0], "vn": r["v"][:, 1], "vu": r["v"][:, 2],
                      "yaw_deg": np.degrees(r["yaw"]),
                      **{f"sig_{k}": r["sig"][:, i] for i, k in enumerate(
                          ["e", "n", "u", "ve", "vn", "vu", "roll", "pitch", "yaw",
                           "bax", "bay", "baz", "bgx", "bgy", "bgz"])}}).to_csv(a.csv, index=False)
        print("\nwrote", a.csv)
    if a.plot:
        plot(inp, r, ev, a.plot)
        print("wrote", a.plot)
        if a.zoom:
            zp = a.plot.with_name(a.plot.stem + "_zoom" + a.plot.suffix)
            plot_zoom(inp, r, ev, a.zoom, zp)
            print("wrote", zp)
    return 0


def plot(inp, r, ev, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = inp.gt_t[0]
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(inp.gt_p[:, 0], inp.gt_p[:, 1], "k-", lw=1.2, label="GT")
    ax.plot(inp.gnss_p[:, 0], inp.gnss_p[:, 1], ".", ms=3, color="tab:orange", label="GNSS")
    rej = ~r["gnss_used"]
    if rej.any():
        k = np.isin(inp.gnss_t, r["gnss_t"][rej])
        ax.plot(inp.gnss_p[k, 0], inp.gnss_p[k, 1], "x", ms=5, color="tab:red", label="GNSS rejected")
    ax.plot(r["p"][:, 0], r["p"][:, 1], "-", lw=1, color="tab:blue", label="ESKF")
    ax.set_aspect("equal"); ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    ax.legend(loc="best"); ax.set_title("top view")
    tt = ev["t"] - t0
    sig_h = np.interp(ev["t"], r["t"], np.hypot(r["sig"][:, 0], r["sig"][:, 1]))
    a1 = fig.add_subplot(3, 2, 2)
    a1.plot(ev["gnss_t"] - t0, np.hypot(ev["gnss_d"][:, 0], ev["gnss_d"][:, 1]), ".", ms=3,
            color="tab:orange", label="GNSS")
    a1.plot(tt, np.hypot(ev["d"][:, 0], ev["d"][:, 1]), lw=1, label="ESKF")
    a1.plot(tt, 3 * sig_h, "--", lw=0.8, color="gray", label="ESKF 3σ")
    a1.set_ylabel("horizontal err (m)"); a1.set_ylim(0, max(10, np.percentile(3 * sig_h, 95)))
    a1.legend(loc="upper right", ncol=3)
    a2 = fig.add_subplot(3, 2, 4, sharex=a1)
    sy = np.degrees(np.interp(ev["t"], r["t"], r["sig"][:, 8]))
    a2.fill_between(tt, -3 * sy, 3 * sy, alpha=0.2, lw=0)
    a2.plot(tt, np.degrees(ev["dyaw"]), lw=1)
    a2.set_ylabel("yaw err (deg)")
    a3 = fig.add_subplot(3, 2, 6, sharex=a1)
    a3.plot(r["t"] - t0, r["bg"][:, 2] * 1e3, label="bg_z (mrad/s)")
    a3.plot(r["t"] - t0, r["ba"][:, 0] * 10, label="ba_x ×10 (m/s²)")
    a3.plot(r["t"] - t0, r["ba"][:, 2] * 10, label="ba_z ×10 (m/s²)")
    a3.set_xlabel("t since first GT (s)"); a3.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def plot_zoom(inp, r, ev, win, path):
    """East/north error of ESKF and GNSS, NIS, speed and yaw rate in a time window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = inp.gt_t[0]
    a, b = win
    m = (ev["t"] - t0 >= a) & (ev["t"] - t0 <= b)
    mg = (ev["gnss_t"] - t0 >= a) & (ev["gnss_t"] - t0 <= b)
    mr = (r["gnss_t"] - t0 >= a) & (r["gnss_t"] - t0 <= b)
    mt = (inp.gt_t - t0 >= a) & (inp.gt_t - t0 <= b)
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for j, (lab, c) in enumerate([("east", "tab:blue"), ("north", "tab:green")]):
        ax[j].plot(ev["t"][m] - t0, ev["d"][m, j], color=c, lw=1.2, label=f"ESKF {lab} err")
        ax[j].plot(ev["gnss_t"][mg] - t0, ev["gnss_d"][mg, j], "o", ms=3, color="tab:orange",
                   label=f"GNSS {lab} err")
        ax[j].axhline(0, color="k", lw=0.6)
        ax[j].set_ylabel("m"); ax[j].legend(loc="upper right", ncol=2)
    used = r["gnss_used"][mr]
    ax[2].semilogy(r["gnss_t"][mr][used] - t0, r["gnss_nis"][mr][used], "o", ms=3, label="NIS used")
    if (~used).any():
        ax[2].semilogy(r["gnss_t"][mr][~used] - t0, r["gnss_nis"][mr][~used], "x", color="tab:red",
                       label="NIS rejected")
    ax[2].axhline(3, color="gray", lw=0.6); ax[2].axhline(offline.CHI2_3_999, color="tab:red", lw=0.6)
    ax[2].set_ylabel("NIS"); ax[2].legend(loc="upper right", ncol=2)
    sp = np.hypot(inp.gt_v[mt, 0], inp.gt_v[mt, 1])
    yaw = np.unwrap([offline.yaw_of(R) for R in inp.gt_R[mt]])
    ax[3].plot(inp.gt_t[mt] - t0, sp, color="k", label="GT speed (m/s)")
    if mt.sum() > 2:
        ax[3].plot(inp.gt_t[mt][1:] - t0, np.degrees(np.diff(yaw) / np.diff(inp.gt_t[mt])),
                   color="tab:purple", label="GT yaw rate (deg/s)")
    ax[3].axhline(0, color="k", lw=0.6); ax[3].legend(loc="upper right", ncol=2)
    ax[3].set_xlabel("t since first GT (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    sys.exit(main())
