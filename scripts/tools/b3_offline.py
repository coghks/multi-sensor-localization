#!/usr/bin/env python3
"""Weeks 9-12 S6 (B3): GNSS + IMU + LiDAR odometry against B1 (GNSS + IMU), on a converted bag.

  python scripts/tools/b3_offline.py BAG CONFIG lo.csv --plot b3.png          # lo.csv: lidar_odom.py --csv
  python scripts/tools/b3_offline.py BAG CONFIG lo.csv --outage 100 200       # drop GNSS there

All runs: --sigma-v-min 50 --nhc 0.2 --zupt 0.2, NHC direction --nhc-yaw. Reported per run:
  horizontal / vertical / yaw error against ground truth, NEES (2 and 1 when honest)
  outage     largest horizontal error inside the GNSS outage (longest gap, or --outage)
  LiDAR      share of relative poses accepted and their mean NIS (6 when the sigmas are honest)
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import offline  # noqa: E402

D = 180 / np.pi
_inp = _lo = None


def _load(bag, cfg, csv):
    global _inp, _lo
    _inp, _lo = offline.load_bag(bag, cfg), offline.load_lidar_odom(csv, cfg)


def _run(job):
    use_lo, o = job
    r = offline.run(_inp, o, _lo if use_lo else None)
    ev = offline.evaluate(_inp, r)
    t0 = _inp.gt_t[0]
    if o.outage:
        gap = o.outage
    else:
        g = _inp.gnss_t[(_inp.gnss_t >= t0) & (_inp.gnss_t <= r["t"][-1])] - t0
        i = int(np.argmax(np.diff(g)))
        gap = (g[i], g[i + 1])
    out = {k: ev[k] for k in ("d", "dyaw", "nees_h", "nees_yaw", "h", "v", "yaw_deg", "h_in3sig")}
    m = (r["t"] >= _inp.gt_t[0]) & (r["t"] <= _inp.gt_t[-1])
    out.update(t=ev["t"] - t0, p=r["p"][m], gap=gap, lo_used=r["lo_used"], lo_nis=r["lo_nis"], lo_t=r["lo_t"] - t0,
               gt=(_inp.gt_t - t0, _inp.gt_p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("lo")
    ap.add_argument("--nhc-yaw", type=float, default=-1.5, help="direction of straight driving in base_link [deg]")
    ap.add_argument("--outage", type=float, nargs=2, metavar=("A", "B"), help="drop GNSS, s after first GT")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    acc = float(cfg.get("eskf", {}).get("static_acc_std", 0.08))

    def opt(scale, k=1.0):
        d = offline.Options
        return d(sigma_v_min=50, nhc_sigma=0.2, zupt_sigma=0.2, static_acc_std_thr=acc, nhc_yaw=a.nhc_yaw / D,
                 gnss_scale=scale, outage=tuple(a.outage) if a.outage else None,
                 lo_sigma_p=d.lo_sigma_p * k, lo_sigma_p_rel=d.lo_sigma_p_rel * k, lo_sigma_th=d.lo_sigma_th * k)

    runs = [("B1  GNSS x3", (False, opt(3))), ("B3  GNSS x3", (True, opt(3))),
            ("B3  GNSS x3, LiDAR x3", (True, opt(3, 3))), ("B3  GNSS x5", (True, opt(5))),
            ("B3  GNSS x1", (True, opt(1)))]
    with ProcessPoolExecutor(a.jobs, initializer=_load, initargs=(a.bag, cfg, a.lo)) as ex:
        res = list(ex.map(_run, [j for _, j in runs]))

    gap = res[0]["gap"]
    print(f"{a.bag}   LiDAR odometry {a.lo}, mounting yaw {cfg.get('lidar_imu_yaw_deg', 0.0):+.2f} deg")
    print(f"  GNSS outage {gap[0]:.0f}-{gap[1]:.0f} s ({gap[1] - gap[0]:.0f} s{', dropped' if a.outage else ''})\n")
    print("  run (sigma scale)       |  horizontal [m]          outage   NEES   in 3s |  vertical [m]   |  yaw [deg]               NEES |  LiDAR")
    print("                          |  median   p90    max      max      (2)   98.9% |  median   max   |  signed  median   max     (1) |  used %   NIS (6)")
    for (name, _), r in zip(runs, res):
        h, v, w = r["h"], r["v"], r["yaw_deg"]
        e = np.hypot(r["d"][:, 0], r["d"][:, 1])
        m = (r["t"] >= gap[0]) & (r["t"] <= gap[1])
        L = f"{r['lo_used'].mean() * 100:6.1f}   {r['lo_nis'][r['lo_used']].mean():6.1f}" if len(r["lo_used"]) else "     -        -"
        print(f"  {name:<22}  |  {h[0]:5.2f}  {h[1]:5.2f}  {h[2]:6.2f}   {e[m].max() if m.any() else np.nan:6.2f}   {np.mean(r['nees_h']):5.1f}  {r['h_in3sig'] * 100:5.1f}  |"
              f"  {v[0]:5.2f}  {v[2]:6.2f}  |  {np.median(r['dyaw']) * D:+5.2f}   {w[0]:5.2f}  {w[2]:6.2f}   {np.mean(r['nees_yaw']):5.1f} |  {L}")
    if a.plot:
        plot(a.plot, runs, res, gap)
        print("wrote", a.plot)
    return 0


def plot(path, runs, res, gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = plt.figure(figsize=(17, 11))
    ax = [f.add_subplot(3, 2, 1)]
    ax += [f.add_subplot(3, 2, i, sharex=ax[0]) for i in (3, 5)]
    tr = f.add_subplot(1, 2, 2)
    for (name, _), r in list(zip(runs, res))[:4]:
        ax[0].plot(r["t"], np.hypot(r["d"][:, 0], r["d"][:, 1]), lw=1, label=name)
        ax[1].plot(r["t"], r["dyaw"] * D, lw=1)
        ax[2].semilogy(r["t"], np.maximum(r["nees_h"], 1e-2), lw=0.8)
    for (name, _), r, c in zip(runs[:2], res[:2], ("tab:blue", "tab:orange")):
        m = (r["t"] >= gap[0]) & (r["t"] <= gap[1])
        tr.plot(r["p"][:, 0], r["p"][:, 1], c=c, lw=0.6, alpha=0.5)
        tr.plot(r["p"][m, 0], r["p"][m, 1], c=c, lw=2, label=f"{name}, outage")
    tr.plot(res[0]["gt"][1][:, 0], res[0]["gt"][1][:, 1], "k--", lw=0.8, label="ground truth")
    tr.set_aspect("equal", adjustable="datalim"); tr.legend(); tr.set_xlabel("east [m]"); tr.set_ylabel("north [m]")
    tr.set_title(f"trajectory, thick = GNSS outage {gap[0]:.0f}-{gap[1]:.0f} s"); tr.grid(alpha=0.3)
    ax[2].axhline(2, color="k", lw=1); ax[2].axhline(9.21, color="k", lw=1, ls=":")
    for x, l in zip(ax, ("horizontal error [m]", "yaw error [deg]", "horizontal NEES (2 = honest)")):
        x.axvspan(*gap, color="tab:red", alpha=0.08); x.set_ylabel(l); x.grid(alpha=0.3)
    ax[0].legend(); ax[2].set_xlabel("t [s]")
    f.tight_layout(); f.savefig(path, dpi=110)


if __name__ == "__main__":
    sys.exit(main())
