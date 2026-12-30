#!/usr/bin/env python3
"""Weeks 9-12 S5a: is B1 (GNSS + IMU ESKF) as sure as it should be, before LiDAR is added?

  python scripts/tools/b1_consistency.py BAG CONFIG --nhc-yaw -1.5 --plot b1.png

Runs B1 (--sigma-v-min 50 --nhc 0.2 --zupt 0.2) with and without the measured direction of
straight driving, and with the GNSS sigma scaled by 1, 2, 3, 5. Reported per run:
  errors   against ground truth, horizontal and yaw
  NEES     error^2 / own variance, mean over the run; expected 2 (horizontal) and 1 (yaw).
           20 instead of 2 means the filter believes it is sqrt(10) = 3 times better than it is.
  in 3s    share of epochs inside 3 sigma, 98.9 % (horizontal) / 99.7 % (yaw) when honest
Also the correlation time of the GNSS error, the reason for scaling: the filter assumes that
every fix has a new, independent error.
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


def correlation_time(t, d) -> float:
    """First lag [s] at which the autocorrelation of the horizontal GNSS error drops below 1/e."""
    x = d[:, :2] - np.median(d[:, :2], axis=0)
    x = np.clip(x, *np.percentile(x, (2, 98)))                      # single outliers would hide it
    dt = np.median(np.diff(t))
    for lag in range(1, len(t) // 3):
        ok = np.abs(t[lag:] - t[:-lag] - lag * dt) < 0.3 * dt        # no pairs across an outage
        if ok.sum() > 20 and np.mean(np.sum(x[lag:][ok] * x[:-lag][ok], 1)) < np.mean(np.sum(x * x, 1)) / np.e:
            return lag * dt
    return np.nan


_inp = None


def _load(bag, cfg):
    global _inp
    _inp = offline.load_bag(bag, cfg)


def _run(o):
    ev = offline.evaluate(_inp, offline.run(_inp, o))
    return {k: ev[k] for k in ("t", "d", "dyaw", "nees_h", "nees_yaw", "h", "yaw_deg", "h_in3sig", "yaw_in3sig",
                               "gnss_t", "gnss_d")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("--nhc-yaw", type=float, default=0.0, help="direction of straight driving in base_link [deg]")
    ap.add_argument("--scales", type=float, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    acc = float(cfg.get("eskf", {}).get("static_acc_std", 0.08))
    runs = [(0.0, 1.0)] + [(a.nhc_yaw, s) for s in a.scales]
    opts = [offline.Options(sigma_v_min=50, nhc_sigma=0.2, zupt_sigma=0.2, static_acc_std_thr=acc,
                            nhc_yaw=y / D, gnss_scale=s, duration=a.duration) for y, s in runs]
    with ProcessPoolExecutor(a.jobs, initializer=_load, initargs=(a.bag, cfg)) as ex:
        res = list(ex.map(_run, opts))

    e = res[0]
    print(f"{a.bag}")
    print(f"  GNSS horizontal error: correlation time {correlation_time(e['gnss_t'], e['gnss_d']):.0f} s"
          f" (one fix per {np.median(np.diff(e['gnss_t'])):.1f} s)")
    print("\n  NHC yaw  GNSS sigma |  horizontal [m]          NEES    in 3s |  yaw [deg]                     NEES    in 3s")
    print("    [deg]      x      |  median   p90    max    (2)     98.9% |  signed  median   p90    max    (1)     99.7%")
    for (y, s), r in zip(runs, res):
        h, w = r["h"], r["yaw_deg"]
        print(f"    {y:+5.2f}   {s:5.1f}    |  {h[0]:5.2f}  {h[1]:5.2f}  {h[2]:6.2f}  {np.mean(r['nees_h']):6.1f}  {r['h_in3sig'] * 100:6.1f}  |"
              f"  {np.median(r['dyaw']) * D:+5.2f}   {w[0]:5.2f}  {w[1]:5.2f}  {w[2]:6.2f}  {np.mean(r['nees_yaw']):6.1f}  {r['yaw_in3sig'] * 100:6.1f}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
        t0 = e["t"][0]
        for (y, s), r in zip(runs, res):
            lab = f"NHC yaw {y:+.2f} deg, GNSS sigma x{s:g}"
            t = r["t"] - t0
            ax[0].plot(t, np.hypot(r["d"][:, 0], r["d"][:, 1]), lw=1, label=lab)
            ax[1].plot(t, r["dyaw"] * D, lw=1)
            ax[2].semilogy(t, np.maximum(r["nees_h"], 1e-2), lw=0.8)
        ax[2].axhline(2, color="k", lw=1); ax[2].axhline(9.21, color="k", lw=1, ls=":")
        for x, l in zip(ax, ("horizontal error [m]", "yaw error [deg]", "horizontal NEES (solid 2 = mean, dotted 99 %)")):
            x.set_ylabel(l); x.grid(alpha=0.3)
        ax[0].legend(); ax[2].set_xlabel("t [s]")
        f.tight_layout(); f.savefig(a.plot, dpi=110)
        print("wrote", a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
