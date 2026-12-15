#!/usr/bin/env python3
"""Delta drift check (G0): is host - UTC constant over the whole UrbanNav bag?

Usage:
    python scripts/audit/urbannav_delta_drift.py ~/data/urbannav/1/2019-04-28-20-58-02.bag [--segments 4]

The converter uses one constant Delta = host - UTC (config host_minus_utc_s). If the
recording PC's clock drifts, IMU/LiDAR (host clock) slide against GNSS/GT (UTC).
Two independent paths, per time segment:

  A. u-blox bound:  record_time - receiver_UTC_epoch (/ublox_node/fix header) =
     Delta + latency, latency >= 0  ->  min over the segment = upper bound of Delta.
     Precise to ~ms, but it is a BOUND (latency floor may change), not Delta itself.
  B. yaw-rate cross-correlation: IMU up-axis gyro (host) vs GT yaw rate (INSPVAX, UTC)
     -> Delta directly. Resolution ~ +-0.1 s (1 Hz GT); needs turns in the segment.

Read:
  * B within A's bound in every segment (B <= A_min)          -> consistent
  * A_min trend across segments (ms / min)                    -> clock drift, if latency
    floor is stable; compare with the converter's error budget (0.1 s ~ 0.5 m at 5 m/s)
  * B trend: only meaningful if larger than its resolution
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

GPS_EPOCH, LEAP, WEEK = 315964800, 18, 604800


def win_mean(t: np.ndarray, x: np.ndarray, centres: np.ndarray, half: float) -> np.ndarray:
    """Mean of x over [c - half, c + half] for each centre (NaN if < 10 samples)."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.searchsorted(t, centres - half)
    hi = np.searchsorted(t, centres + half)
    n = hi - lo
    out = np.full(centres.size, np.nan)
    ok = n >= 10
    out[ok] = (cs[hi[ok]] - cs[lo[ok]]) / n[ok]
    return out


def xcorr(ti, gz, tg, yaw_rate, sel, shifts, half):
    rs = []
    for sh in shifts:
        g = win_mean(ti, gz, tg[sel] + sh, half)
        ok = np.isfinite(g)
        rs.append(abs(np.corrcoef(yaw_rate[sel][ok], g[ok])[0, 1]) if ok.sum() > 20 else np.nan)
    rs = np.array(rs)
    if np.all(np.isnan(rs)):
        return np.nan, np.nan, np.nan
    k = int(np.nanargmax(rs))
    best = shifts[k]
    if 0 < k < rs.size - 1 and np.isfinite(rs[k - 1:k + 2]).all():
        y0, y1, y2 = rs[k - 1], rs[k], rs[k + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            best = shifts[k] + 0.5 * (y0 - y2) / den * (shifts[1] - shifts[0])
    step = shifts[1] - shifts[0]
    j = int(round(0.1 / step))
    side = np.nanmean([rs[max(k - j, 0)], rs[min(k + j, rs.size - 1)]])
    return best, rs[k], side


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("--segments", type=int, default=4)
    ap.add_argument("--center", type=float, default=2.29, help="search centre for B [s]")
    ap.add_argument("--span", type=float, default=0.6, help="search +- span for B [s]")
    ap.add_argument("--imu", default="/imu/data")
    ap.add_argument("--gyro-axis", default="z", choices="xyz", help="IMU up axis (RFU -> z, B4)")
    ap.add_argument("--gt", default="/novatel_data/inspvax")
    ap.add_argument("--gnss", default="/ublox_node/fix")
    ap.add_argument("--turn", type=float, default=0.05, help="|yaw rate| counted as turning [rad/s]")
    a = ap.parse_args()

    ti, gz, tg, az, tf, rf = [], [], [], [], [], []
    ax = "xyz".index(a.gyro_axis)
    with AnyReader([a.bag.expanduser()]) as r:
        conns = [c for c in r.connections if c.topic in (a.imu, a.gt, a.gnss)]
        for c, t_rec, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == a.imu:
                ti.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                w = m.angular_velocity
                gz.append((w.x, w.y, w.z)[ax])
            elif c.topic == a.gt:
                tg.append(GPS_EPOCH + m.header.gps_week * WEEK + m.header.gps_week_seconds / 1000.0 - LEAP)
                az.append(m.azimuth)
            else:
                tf.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                rf.append(t_rec * 1e-9)
    ti, gz = map(np.array, (ti, gz))
    o = np.argsort(ti); ti, gz = ti[o], gz[o]
    tg, az = map(np.array, (tg, az))
    o = np.argsort(tg); tg, az = tg[o], az[o]
    tf, rf = map(np.array, (tf, rf))
    off = rf - tf  # Delta + latency
    yaw_rate = -np.gradient(np.unwrap(np.radians(az)), tg)  # azimuth is CW from north

    t0, t1 = tg[0], tg[-1]
    edges = np.linspace(t0, t1, a.segments + 1)
    shifts = np.arange(a.center - a.span, a.center + a.span + 1e-9, 0.01)
    print(f"IMU {ti.size}, GT {tg.size} epochs over {t1 - t0:.0f} s, u-blox {tf.size};"
          f" {a.segments} segments, B searched {shifts[0]:.2f}..{shifts[-1]:.2f} s")
    print(f"\n  {'seg':>3} {'t [s]':>11} {'turn':>5} | {'A: ublox min':>12} {'med':>7} {'n':>4} |"
          f" {'B: xcorr':>8} {'|r|':>6} {'|r|+-0.1':>8} | B<=A")
    cen, A, B = [], [], []
    for s in range(a.segments):
        lo, hi = edges[s], edges[s + 1]
        sel = (tg >= lo) & (tg <= hi) & np.isfinite(yaw_rate)
        turn = int((np.abs(yaw_rate[sel]) > a.turn).sum())
        fs = (tf >= lo) & (tf <= hi)
        amin = off[fs].min() if fs.any() else np.nan
        amed = np.median(off[fs]) if fs.any() else np.nan
        b, rpk, rside = xcorr(ti, gz, tg, yaw_rate, sel, shifts, 1.0) if turn >= 5 else (np.nan,) * 3
        ok = "-" if np.isnan(b) or np.isnan(amin) else ("yes" if b <= amin + 1e-3 else "NO")
        print(f"  {s:>3} {lo - t0:5.0f}-{hi - t0:<5.0f} {turn:>5} | {amin:12.4f} {amed:7.4f} {int(fs.sum()):>4} |"
              f" {b:8.3f} {rpk:6.4f} {rside:8.4f} | {ok}")
        cen.append(0.5 * (lo + hi) - t0); A.append(amin); B.append(b)
    cen, A, B = map(np.array, (cen, A, B))

    def trend(y, label, unit_scale, unit):
        ok = np.isfinite(y)
        if ok.sum() < 2:
            print(f"  {label}: too few segments")
            return
        k, _ = np.polyfit(cen[ok], y[ok], 1)
        print(f"  {label}: slope {k * 60 * unit_scale:+.2f} {unit}/min, "
              f"range {np.nanmin(y) * unit_scale:.1f}..{np.nanmax(y) * unit_scale:.1f} {unit}")

    print("\nTrends across segments")
    trend(A, "A (ublox min = Delta upper bound)", 1e3, "ms")
    trend(B, "B (xcorr Delta)                  ", 1e3, "ms")
    k_all = np.polyfit(tf - t0, off, 1)[0] if tf.size > 2 else np.nan
    print(f"  A all epochs, linear fit of record - UTC: {k_all * 60e3:+.2f} ms/min"
          " (includes latency changes)")
    print("\n  budget: 0.1 s of Delta error = 0.5 m at 5 m/s. A drift well below that over the bag ->"
          " constant Delta is fine.")
    print("  |r|+-0.1 close to |r| = flat peak = B poorly determined in that segment.")


if __name__ == "__main__":
    main()
