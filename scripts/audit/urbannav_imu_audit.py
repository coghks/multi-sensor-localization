#!/usr/bin/env python3
"""UrbanNav IMU audit (G0): units, axes, gravity, bias, saturation, IMU<->GT time offset.

Usage:
    python urbannav_imu_audit.py ~/data/urbannav/1/2019-04-28-20-58-02.bag [--offset 2.35]

Inputs: /imu/data (header.stamp, host clock) and /novatel_data/inspvax (GPS week/sec
in body -> UTC). --offset = rough host - UTC [s] (body-time audit [2] minimum), used
only to find stationary windows and as the centre of the time-offset search.

Checks
  [1] first message: orientation quaternion present? covariances (filled or zero?)
  [2] units / saturation: max |gyro|, max |acc|. A car rarely exceeds ~1 rad/s yaw;
      a max in the tens suggests deg/s.
  [3] stationary windows (INSPVAX speed < 0.05 m/s): mean acc (which axis carries +g?),
      |acc|, gyro mean = bias, gyro / acc std = noise at rest (compare with the yaml).
  [4] axes vs ground truth (1 s windows, moving):
        forward accel  d|v|/dt          -> which IMU axis, sign, slope (~1)
        yaw rate       -d(azimuth)/dt   -> which gyro axis is "up", sign  (azimuth is
                                           clockwise from north, yaw rate is CCW)
        centripetal    |v| * yaw rate   -> which axis points left/right
  [5] time offset: cross-correlate the IMU up-axis gyro (host clock) with the GT yaw rate
      (UTC) over shifts -> host - UTC [s]. Resolution limited by 1 Hz GT; peak refined
      parabolically.
  [6] IMU yaw vs vehicle: straight driving only (|GT yaw rate| < 0.02 rad/s in the
      2 s span), regress the lateral axis on GT forward accel -> slope = tan(yaw
      misalignment) of the IMU's forward axis w.r.t. the direction of travel.
"""
import argparse
import dataclasses
import math
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

GPS_EPOCH, LEAP, WEEK = 315964800, 18, 604800
AX = "xyz"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("--offset", type=float, default=2.35, help="rough host - UTC [s]")
    ap.add_argument("--imu", default="/imu/data")
    ap.add_argument("--gt", default="/novatel_data/inspvax")
    a = ap.parse_args()

    ti, gyr, acc, first = [], [], [], None
    tg, vn, ve, az = [], [], [], []
    with AnyReader([a.bag.expanduser()]) as r:
        conns = [c for c in r.connections if c.topic in (a.imu, a.gt)]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == a.imu:
                first = first or m
                ti.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                gyr.append((m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
                acc.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
            else:
                sow = m.header.gps_week_seconds / 1000.0
                tg.append(GPS_EPOCH + m.header.gps_week * WEEK + sow - LEAP)
                vn.append(m.north_velocity); ve.append(m.east_velocity); az.append(m.azimuth)
    ti, gyr, acc = np.array(ti), np.array(gyr), np.array(acc)
    o = np.argsort(ti); ti, gyr, acc = ti[o], gyr[o], acc[o]
    tg, vn, ve, az = map(np.array, (tg, vn, ve, az))
    o = np.argsort(tg); tg, vn, ve, az = tg[o], vn[o], ve[o], az[o]
    spd = np.hypot(vn, ve)
    print(f"IMU {ti.size} msgs, {ti[-1] - ti[0]:.1f} s | GT {tg.size} epochs, {tg[-1] - tg[0]:.1f} s")

    # [1]
    print("\n[1] first IMU message")
    for f in ("orientation", "orientation_covariance", "angular_velocity_covariance",
              "linear_acceleration_covariance"):
        v = getattr(first, f)
        v = dataclasses.asdict(v) if dataclasses.is_dataclass(v) else np.round(np.asarray(v), 6).tolist()
        print(f"    {f:<32} {v}")
    print(f"    frame_id {first.header.frame_id!r}")

    # [2]
    print("\n[2] units / saturation")
    print(f"    |gyro| max {np.linalg.norm(gyr, axis=1).max():.3f}, per-axis max abs "
          f"{np.abs(gyr).max(axis=0).round(3).tolist()}  (rad/s expected; tens -> deg/s?)")
    print(f"    |acc|  max {np.linalg.norm(acc, axis=1).max():.3f}, per-axis max abs "
          f"{np.abs(acc).max(axis=0).round(3).tolist()}")
    for name, x in (("gyro", gyr), ("acc", acc)):
        mx = np.abs(x).max(axis=0)
        flat = [int((x[:, k] == x[:, k].max()).sum() + (x[:, k] == x[:, k].min()).sum()) for k in range(3)]
        print(f"    {name}: samples sitting at the per-axis extreme (clipping hint): {flat}")

    # [3] stationary windows: GT speed < 0.05 for >= 3 consecutive epochs, host time = utc + offset
    print("\n[3] stationary windows (GT speed < 0.05 m/s, >= 3 s, 0.5 s trimmed each end)")
    still = spd < 0.05
    wins, i = [], 0
    while i < still.size:
        if still[i]:
            j = i
            while j + 1 < still.size and still[j + 1]:
                j += 1
            if tg[j] - tg[i] >= 3:
                wins.append((tg[i] + a.offset + 0.5, tg[j] + a.offset - 0.5))
            i = j + 1
        else:
            i += 1
    t_first = tg[0] + a.offset
    for lo, hi in wins:
        m = (ti >= lo) & (ti <= hi)
        if m.sum() < 50:
            continue
        ma, mg = acc[m].mean(axis=0), gyr[m].mean(axis=0)
        print(f"    t {lo - t_first:7.1f}~{hi - t_first:7.1f} s ({m.sum():5d} smp)  "
              f"acc mean {ma.round(3).tolist()} |a| {np.linalg.norm(ma):.3f}  "
              f"gyro bias {mg.round(5).tolist()} rad/s")
        print(f"    {'':31}acc std {acc[m].std(axis=0).round(4).tolist()}  gyro std {gyr[m].std(axis=0).round(5).tolist()}")
    if not wins:
        print("    none")

    # GT-derived signals at epochs (central differences, 2 s span)
    a_long = np.gradient(spd, tg)
    yaw_rate = -np.radians(np.gradient(np.unwrap(np.radians(az)) * 180 / np.pi, tg))
    a_cent = spd * yaw_rate  # + = toward the left (CCW turn)
    csum_t = ti

    def win_mean(x, centres, half=1.0):
        cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
        lo = np.searchsorted(csum_t, centres - half)
        hi = np.searchsorted(csum_t, centres + half)
        n = np.maximum(hi - lo, 1)[:, None]
        out = (cs[hi] - cs[lo]) / n
        out[(hi - lo) < 20] = np.nan
        return out

    # [4] axes
    print("\n[4] axes vs ground truth (moving epochs, IMU averaged over the same 2 s span)")
    moving = spd > 1.0
    Ai = win_mean(acc, tg + a.offset)
    Gi = win_mean(gyr, tg + a.offset)
    for label, ref, X in (("forward accel d|v|/dt", a_long, Ai), ("yaw rate -d(az)/dt", yaw_rate, Gi),
                          ("centripetal |v|*yaw (+left)", a_cent, Ai)):
        ok = moving & np.isfinite(X).all(axis=1) & np.isfinite(ref)
        res = []
        for k in range(3):
            x = X[ok, k]
            r = np.corrcoef(ref[ok], x)[0, 1]
            slope = np.polyfit(ref[ok], x, 1)[0]
            res.append((r, slope))
        best = int(np.argmax([abs(r) for r, _ in res]))
        cells = "  ".join(f"{AX[k]}: r {res[k][0]:+.2f} slope {res[k][1]:+.2f}" for k in range(3))
        sign = "+" if res[best][0] > 0 else "-"
        print(f"    {label:<28} {cells}   -> {sign}{AX[best]}")
    print("    read: forward -> 'which axis is front', yaw -> 'which axis is up', centripetal -> '+ axis = left?'")

    # [5] time offset by cross-correlation of yaw rate
    print("\n[5] time offset (host - UTC) by yaw-rate cross-correlation")
    up = int(np.argmax([abs(np.corrcoef(yaw_rate[moving & np.isfinite(Gi).all(1)],
                                        Gi[moving & np.isfinite(Gi).all(1), k])[0, 1]) for k in range(3)]))
    shifts = np.arange(a.offset - 1.5, a.offset + 1.5001, 0.01)
    rs = []
    for sh in shifts:
        g = win_mean(gyr[:, [up]], tg + sh)[:, 0]
        ok = np.isfinite(g)
        rs.append(np.corrcoef(yaw_rate[ok], g[ok])[0, 1] if ok.sum() > 30 else np.nan)
    rs = np.abs(np.array(rs))
    k = int(np.nanargmax(rs))
    best = shifts[k]
    if 0 < k < rs.size - 1:  # parabolic refinement
        y0, y1, y2 = rs[k - 1], rs[k], rs[k + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            best = shifts[k] + 0.5 * (y0 - y2) / den * 0.01
    print(f"    gyro axis {AX[up]}, best shift {best:.3f} s (|r| {rs[k]:.3f}); "
          f"|r| at --offset {rs[int(np.argmin(np.abs(shifts - a.offset)))]:.3f}")
    curve = "  ".join(f"{d:+.2f}s:{rs[int(np.argmin(np.abs(shifts - (best + d))))]:.3f}"
                      for d in (-0.5, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.5))
    print(f"    |r| around the peak (sharp drop = well determined): {curve}")
    print("    compare with body-time [2]: ublox min offset = clock offset + latency upper bound")

    # [6] IMU yaw misalignment from straight driving
    print("\n[6] IMU yaw vs direction of travel (straight driving, |yaw rate| < 0.02 rad/s)")
    Ai = win_mean(acc, tg + best)
    fwd = int(np.argmax([abs(np.corrcoef(a_long[moving & np.isfinite(Ai).all(1)],
                                         Ai[moving & np.isfinite(Ai).all(1), k])[0, 1]) for k in range(3)]))
    lat = 0 if fwd != 0 else 1
    yr_span = np.maximum(np.abs(yaw_rate), np.abs(np.roll(yaw_rate, 1)))
    ok = moving & (yr_span < 0.02) & np.isfinite(Ai).all(1) & (np.abs(a_long) > 0.05)
    if ok.sum() >= 10:
        A = np.vstack([a_long[ok], np.ones(ok.sum())]).T
        (k_lat, c_lat), *_ = np.linalg.lstsq(A, Ai[ok, lat], rcond=None)
        (k_fwd, _), *_ = np.linalg.lstsq(A, Ai[ok, fwd], rcond=None)
        ang = math.degrees(math.atan2(k_lat, k_fwd))
        print(f"    epochs {ok.sum()}, forward axis {AX[fwd]} slope {k_fwd:+.3f}, lateral axis {AX[lat]} slope {k_lat:+.3f}")
        print(f"    -> forward accel leaks into {AX[lat]} at {ang:+.2f} deg "
              f"(+ = toward +{AX[lat]}); 0 = IMU {AX[fwd]} axis aligned with travel")
    else:
        print(f"    too few straight epochs ({ok.sum()})")


if __name__ == "__main__":
    main()
