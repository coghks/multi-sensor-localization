#!/usr/bin/env python3
"""Weeks 9-10 S2a: when was each LiDAR point measured? (deskew prerequisites)

Answers, per converted bag (/lidar/points):
  [1] format       fields, points per scan, file order (firing order or ring-sorted)
  [2] time field   range -> header.stamp = scan start or end; az(t) slope -> spin
                   direction and period; azimuth at the first point -> fixed cut angle
                   or drifting (packet-count cut)
  [3] file order   time from the unwrapped azimuth along the file (firing order),
                   checked against the time field on MU1 -> usable for 20190428
  [4] seam         azimuth band measured twice / never (density, 1 deg bins). Weak:
                   finds the cut in ~30 % of scans only (S2a), superseded by [3].

  python scripts/audit/lidar_point_time_audit.py ~/data/bags/urbannav_mu1 [--every 20] [--max 300] [--plot mu1.png]
  python scripts/audit/lidar_point_time_audit.py ~/data/bags/urbannav_20190428 --plot 2019.png

Reading is the slow part (~2 MB per scan): --every 20 --max 300 reads 300 scans spread
over the first 6000.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy.lidar import cloud, timing  # noqa: E402


def q(x, unit="", nd=2):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "n/a"
    p = np.percentile(x, [0, 50, 100])
    return f"min {p[0]:.{nd}f}  median {p[1]:.{nd}f}  max {p[2]:.{nd}f} {unit}".rstrip()


def circ_spread_deg(a_deg):
    a = np.deg2rad(np.asarray(a_deg, float))
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan, np.nan
    m = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    d = np.rad2deg(np.angle(np.exp(1j * (a - m))))
    return float(np.rad2deg(m)), float(np.std(d))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--rate", type=float, default=-3603.0,
                    help="spin rate [deg/s] for time-from-file-order (MU1 time field: -3603, CW)")
    a = ap.parse_args()
    a.rate = np.deg2rad(a.rate)

    rows, first, stamps = [], None, []
    for k, s in enumerate(cloud.iter_scans(a.bag, every=a.every)):
        if k >= a.max:
            break
        first = first or s
        stamps.append(s.stamp)
        z = timing.seam_from_density(s.xyz, s.ring)
        row = dict(stamp=s.stamp, n_raw=s.n_raw, n=len(s.xyz),
                   ring_runs=int(np.count_nonzero(np.diff(s.ring)) + 1),
                   coverage=z.coverage_deg, res=z.res_deg, overlap=z.overlap_deg,
                   seam=z.center_deg, gap=z.gap_deg, gap_c=z.gap_center_deg, ratio=z.ratio)
        t_ord = timing.times_from_order(s.xyz, a.rate)
        u = np.unwrap(timing.azimuth(s.xyz))
        row.update(order_span=t_ord[-1], back=float(np.mean(np.sign(a.rate) * np.diff(u) < -np.deg2rad(1))))
        if s.time is not None:
            r = timing.rotation_from_time(s.xyz, s.ring, s.time)
            row.update(t_min=r.t_min, t_max=r.t_max, rate=np.rad2deg(r.rate),
                       az_start=np.rad2deg(r.az_start), az_end=np.rad2deg(r.az_end),
                       fit=r.fit_rms_deg,
                       order_vs_time=float(np.corrcoef(np.arange(len(s.time)), s.time)[0, 1]))
            d = t_ord - (s.time - s.time[0])               # both relative to the file's first point
            row.update(ord_rms=float(np.sqrt(np.mean(d ** 2))), ord_max=float(np.max(np.abs(d))))
            row["az_t"] = (s.time, np.rad2deg(timing.azimuth(s.xyz)), s.ring)
        rows.append(row)
        if k % 50 == 0:
            print(f"  read {k + 1} scans ...", file=sys.stderr)
    if not rows:
        print("no scans")
        return 1
    col = lambda k: np.array([r.get(k, np.nan) for r in rows], float)    # noqa: E731
    has_time = "t_min" in rows[0]
    print(f"{a.bag}: {len(rows)} scans (every {a.every}th)\n")

    print("[1] format")
    print(f"  fields {first.fields}")
    print(f"  points per scan (incl. NaN)  {q(col('n_raw'), '', 0)}")
    print(f"  finite points                {q(col('n'), '', 0)}")
    print(f"  ring changes along file order {q(col('ring_runs'), '', 0)}"
          f"   (~32 = ring-sorted like KITTI, = points = firing order)")
    dts = np.diff(stamps) / a.every
    print(f"  stamp period                 {q(dts * 1e3, 'ms')}")

    if has_time:
        print("\n[2] per-point time field [s] (relative to header.stamp)")
        print(f"  t_min  {q(col('t_min') * 1e3, 'ms', 1)}")
        print(f"  t_max  {q(col('t_max') * 1e3, 'ms', 1)}")
        tmin, tmax = np.median(col("t_min")), np.median(col("t_max"))
        if tmin > -0.005 and tmax > 0.05:
            print("  -> time in [0, +T]: header.stamp = scan START")
        elif tmax < 0.005 and tmin < -0.05:
            print("  -> time in [-T, 0]: header.stamp = scan END")
        else:
            print("  -> neither: look at the numbers")
        rate = col("rate")
        print(f"  d az / dt  {q(rate, 'deg/s', 0)}  -> {'CW (az decreasing)' if np.median(rate) < 0 else 'CCW'}"
              f", period {360 / abs(np.median(rate)) * 1e3:.1f} ms; line fit RMS {q(col('fit'), 'deg', 3)}")
        m, sd = circ_spread_deg(col("az_start"))
        print(f"  azimuth of the first point: circular mean {m:+.1f} deg, std {sd:.1f} deg"
              f"  -> {'fixed cut angle' if sd < 2 else 'start drifts scan to scan (packet-count cut?)'}")
        print(f"  file order vs time correlation {q(col('order_vs_time'), '', 3)}")

    print("\n[3] time from file order (unwrapped azimuth / spin rate)")
    print(f"  span first -> last point  {q(col('order_span') * 1e3, 'ms', 1)}   (~100 = one turn)")
    print(f"  steps against the spin > 1 deg  {q(col('back') * 100, '%', 3)}   (0 = file order is firing order)")
    if has_time:
        print(f"  vs time field: RMS {q(col('ord_rms') * 1e3, 'ms', 3)}")
        print(f"                 max {q(col('ord_max') * 1e3, 'ms', 3)}")

    print("\n[4] seam from point density (dense rings, 1 deg bins)")
    print(f"  firing resolution  {q(col('res'), 'deg', 3)}")
    print(f"  coverage           {q(col('coverage'), 'deg', 1)}   (> 360 overlap, < 360 gap)")
    print(f"  overlap band width {q(col('overlap'), 'deg', 0)}   found in {np.mean(col('overlap') > 0) * 100:.0f} % of scans")
    print(f"  gap band width     {q(col('gap'), 'deg', 0)}   found in {np.mean(col('gap') > 0) * 100:.0f} % of scans")
    m, sd = circ_spread_deg(col("seam"))
    print(f"  overlap centre     circular mean {m:+.1f} deg, std {sd:.1f} deg")
    if has_time:
        d = np.angle(np.exp(1j * np.deg2rad(col("seam") - col("az_start"))), deg=True)
        print(f"  overlap centre - first-point azimuth (time field): {q(d, 'deg', 1)}"
              "  (small = the density method finds the true cut)")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(1, 3, figsize=(17, 4.8))
        i = np.arange(len(rows)) * a.every
        if has_time:
            ax[0].plot(i, col("az_start"), ".", ms=4, label="first point (time field)")
        ax[0].plot(i, col("seam"), "x", ms=4, label="overlap centre (density)")
        ax[0].plot(i, col("gap_c"), "+", ms=4, label="gap centre (density)")
        ax[0].set_xlabel("scan index"); ax[0].set_ylabel("azimuth [deg]"); ax[0].legend(fontsize=8)
        ax[0].set_title("where does each scan start?")
        r0 = rows[len(rows) // 2]
        ax[1].plot(np.arange(len(r0["ratio"])) - 180 + 0.5, r0["ratio"], lw=1)
        ax[1].axhline(1, c="k", lw=0.5)
        ax[1].set_xlabel("azimuth [deg]"); ax[1].set_ylabel("density / median")
        ax[1].set_title(f"one scan's density, dense rings (scan {len(rows) // 2 * a.every})")
        if has_time:
            t, az, rg = r0["az_t"]
            for k in np.unique(rg)[::8]:
                m = rg == k
                ax[2].plot(t[m] * 1e3, az[m], ".", ms=1, label=f"ring {k}")
            ax[2].set_xlabel("time field [ms]"); ax[2].set_ylabel("azimuth [deg]")
            ax[2].set_title("azimuth vs point time (same scan)"); ax[2].legend(fontsize=8, markerscale=8)
        else:
            ax[2].axis("off")
            ax[2].text(0.5, 0.5, "no per-point time field", ha="center")
        f.tight_layout()
        f.savefig(a.plot, dpi=110)
        print("\nwrote", a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
