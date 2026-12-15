#!/usr/bin/env python3
"""UrbanNav IE ground-truth text audit (G0): what the GT file says, and is the bag INSPVAX the same thing?

Usage:
    python urbannav_gt_txt_audit.py ~/data/urbannav/2/UrbanNav_TST_GT_raw.txt \
        [--bag ~/data/urbannav/2/UrbanNav-HK_TST-20210517_sensors.bag]

The file is an Inertial Explorer export: two header lines (names, units), then one epoch
per line. Latitude / longitude are "D M S" (3 tokens each), everything else 1 token.

  [1] columns, epochs, time: dt, gaps, UTCTime vs GPS week/sec (-> GPS - UTC leap seconds)
  [2] quality Q (IE: 1 fixed, 2 converged float / noisy fixed, 3 converging float,
      4 DGPS, 5 single, 6 unknown): counts and runs on the time axis
  [3] height column name -> datum (H-Ell = WGS84 ellipsoid; H-MSL / orthometric = sea level)
  [4] --bag: match /novatel_data/inspvax to the file by GPS seconds, field by field.
      Identical lat/lon/alt/attitude -> bag GT = this file. position_type == Q per epoch?
      Velocity fields: compared with VelBdyX/Y/Z (body frame) and with ENU velocity
      from differentiated positions -> which frame the bag's "north/east/up" really are.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

GPS_EPOCH, WEEK = 315964800, 604800
R_EARTH = 6378137.0
Q_NAME = {1: "fixed", 2: "converged float/noisy fixed", 3: "converging float", 4: "DGPS",
          5: "single", 6: "unknown"}
DMS_COLS = ("Latitude", "Longitude")


def dms(d: str, m: str, s: str) -> float:
    sign = -1.0 if d.strip().startswith("-") else 1.0
    return sign * (abs(float(d)) + float(m) / 60.0 + float(s) / 3600.0)


def parse_gt_txt(lines: list[str]) -> dict[str, np.ndarray]:
    """IE export -> {column name: array}. Lat/lon (D M S) -> decimal degrees."""
    names = lines[0].split()
    cols: dict[str, list[float]] = {n: [] for n in names}
    for ln in lines[1:]:
        tok = ln.split()
        if not tok:
            continue
        try:
            float(tok[0])
        except ValueError:  # units line / footer
            continue
        out, i = [], 0
        for n in names:
            if n in DMS_COLS:
                out.append(dms(*tok[i:i + 3])); i += 3
            else:
                out.append(float(tok[i])); i += 1
        if i != len(tok):
            raise ValueError(f"token count {len(tok)} != expected {i}: {ln[:60]}")
        for n, v in zip(names, out):
            cols[n].append(v)
    return {n: np.asarray(v) for n, v in cols.items()}


def runs(t: np.ndarray, q: np.ndarray) -> list[tuple[float, float, int, int]]:
    """Consecutive epochs with the same value -> (t_start, t_end, value, n)."""
    out, s = [], 0
    for k in range(1, q.size + 1):
        if k == q.size or q[k] != q[s]:
            out.append((float(t[s]), float(t[k - 1]), int(q[s]), k - s)); s = k
    return out


def enu_vel(t, lat, lon, h):
    """Central-difference ENU velocity from geodetic positions (m/s)."""
    la = np.radians(lat)
    e = np.radians(lon) * R_EARTH * np.cos(la[0])
    n = la * R_EARTH
    return np.gradient(e, t), np.gradient(n, t), np.gradient(h, t)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def read_bag_inspvax(bag: Path, topic: str) -> dict[str, np.ndarray]:
    from rosbags.highlevel import AnyReader
    keys = ["gps_week", "sow", "rec", "latitude", "longitude", "altitude", "undulation",
            "north_velocity", "east_velocity", "up_velocity", "roll", "pitch", "azimuth",
            "position_type", "ins_status", "latitude_std"]
    d = {k: [] for k in keys}
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic == topic]
        for c, t_rec, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            d["gps_week"].append(m.header.gps_week)
            d["sow"].append(m.header.gps_week_seconds / 1000.0)
            d["rec"].append(t_rec / 1e9)
            for k in keys[3:]:
                d[k].append(float(getattr(m, k)))
    return {k: np.asarray(v, float) for k, v in d.items()}


def compare(gt: dict, b: dict) -> None:
    sow_t = gt["GPSTime"]
    idx = {round(s, 2): i for i, s in enumerate(sow_t)}
    pairs = [(j, idx[round(s, 2)]) for j, s in enumerate(b["sow"]) if round(s, 2) in idx]
    print(f"    bag epochs {b['sow'].size}, matched by GPS seconds {len(pairs)}, "
          f"file epochs {sow_t.size}")
    if not pairs:
        return
    jb, jt = map(np.asarray, zip(*pairs))
    dn = np.radians(b["latitude"][jb] - gt["Latitude"][jt]) * R_EARTH
    de = np.radians(b["longitude"][jb] - gt["Longitude"][jt]) * R_EARTH * math.cos(math.radians(gt["Latitude"][0]))
    hz = np.hypot(dn, de)
    hcol = next(c for c in gt if c.startswith("H-") or c.lower().startswith("height"))
    print(f"    horizontal |bag - file|  max {hz.max() * 1000:.2f} mm")
    print(f"    altitude - {hcol:<10}     max |d| {np.abs(b['altitude'][jb] - gt[hcol][jt]).max():.4f} m"
          f"   (bag undulation: {sorted({float(x) for x in b['undulation'].round(3)})[:5]})")
    for bk, tk in (("roll", "Roll"), ("pitch", "Pitch"), ("azimuth", "Heading")):
        d = (b[bk][jb] - gt[tk][jt] + 180) % 360 - 180
        print(f"    {bk:<8} - {tk:<8}         max |d| {np.abs(d).max():.2e} deg")
    rec_utc = b["rec"][jb] - gt["UTCTime"][jt]
    print(f"    bag record time - UTCTime     median {np.median(rec_utc) * 1e3:+.1f} ms, "
          f"max |d| {np.abs(rec_utc).max() * 1e3:.1f} ms")

    q = gt["Q"][jt].astype(int)
    pt = b["position_type"][jb].astype(int)
    same = int((q == pt).sum())
    print(f"    position_type == Q            {same} / {q.size} epochs"
          f"{'   -> position_type IS the IE Q' if same == q.size else ''}")
    if same != q.size:
        print(f"      mismatches (Q, position_type): {Counter(zip(q[q != pt].tolist(), pt[q != pt].tolist())).most_common(6)}")
    print(f"    ins_status values {sorted({int(x) for x in b['ins_status']})}, "
          f"latitude_std values {sorted({float(x) for x in b['latitude_std'].round(4)})[:5]}")

    # velocity: which frame are the bag's north/east/up fields?
    ve, vn, vu = enu_vel(gt["UTCTime"], gt["Latitude"], gt["Longitude"], gt[hcol])
    refs = {"ENU east": ve[jt], "ENU north": vn[jt], "ENU up": vu[jt],
            "VelBdyX": gt["VelBdyX"][jt], "VelBdyY": gt["VelBdyY"][jt], "VelBdyZ": gt["VelBdyZ"][jt]}
    print("    velocity fields: r with ENU-from-positions and with body velocity columns")
    print(f"      {'bag field':<16}" + "".join(f"{k:>11}" for k in refs))
    for bk in ("north_velocity", "east_velocity", "up_velocity"):
        v = b[bk][jb]
        print(f"      {bk:<16}" + "".join(f"{corr(v, r):>+11.2f}" for r in refs.values()))
    for bk in ("north_velocity", "east_velocity", "up_velocity"):  # closest column, value check
        tk = min(("VelBdyX", "VelBdyY", "VelBdyZ"), key=lambda k: np.abs(b[bk][jb] - gt[k][jt]).max())
        print(f"      {bk} closest to {tk}: max |d| {np.abs(b[bk][jb] - gt[tk][jt]).max():.4f} m/s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("txt", type=Path)
    ap.add_argument("--bag", type=Path)
    ap.add_argument("--topic", default="/novatel_data/inspvax")
    a = ap.parse_args()

    lines = a.txt.expanduser().read_text().splitlines()
    gt = parse_gt_txt(lines)
    t = gt["UTCTime"]
    dt = np.diff(t)
    print(f"[1] {a.txt.name}: {t.size} epochs, columns: {' '.join(gt)}")
    print(f"    span {t[-1] - t[0]:.1f} s, dt median {np.median(dt):.3f} s, min {dt.min():.3f}, "
          f"max {dt.max():.3f}, gaps > 1.5 dt: {int((dt > 1.5 * np.median(dt)).sum())}")
    gps_unix = GPS_EPOCH + gt["Week"] * WEEK + gt["GPSTime"]
    leap = gps_unix - t
    print(f"    GPS(week, sec) - UTCTime: {np.median(leap):.3f} s (min {leap.min():.3f}, max {leap.max():.3f})"
          "  -> expect 18 (2017-)")

    q = gt["Q"].astype(int)
    print("\n[2] quality Q")
    for v, n in sorted(Counter(q).items()):
        print(f"    Q{v} {Q_NAME.get(v, '?'):<28} {n:>5}  ({100 * n / q.size:.1f} %)")
    rr = runs(t - t[0], q)
    print(f"    {len(rr)} runs; longest per Q: "
          + ", ".join(f"Q{v} {max(r[3] for r in rr if r[2] == v)} s" for v in sorted(set(q))))
    print("    timeline (t from first epoch, runs >= 10 epochs):")
    for s, e, v, n in rr:
        if n >= 10:
            print(f"      {s:7.0f} ~ {e:7.0f} s  Q{v}  ({n})")

    hcol = next((c for c in gt if c.startswith("H-") or c.lower().startswith("height")), None)
    print(f"\n[3] height column: {hcol} -> "
          + ("WGS84 ellipsoid height" if hcol == "H-Ell" else "check: not 'H-Ell'"))
    if hcol:
        h = gt[hcol]
        print(f"    {hcol}: first {h[0]:.3f}, median {np.median(h):.3f}, min {h.min():.3f}, max {h.max():.3f} m")

    if a.bag:
        print(f"\n[4] bag {a.topic} vs file")
        compare(gt, read_bag_inspvax(a.bag.expanduser(), a.topic))


if __name__ == "__main__":
    main()
