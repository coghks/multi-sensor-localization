#!/usr/bin/env python3
"""NMEA audit (G0): coverage, quality and height datum of a receiver's NMEA log, vs IE ground truth.

Usage:
    python nmea_gga_audit.py UrbanNav-HK-Medium-Urban-1.ublox.f9p.nmea [more.nmea ...] \
        [--gt ~/data/urbannav/2/UrbanNav_TST_GT_raw.txt]

Files can also be read straight from the zip: zip.zip:member.nmea

Only sentences with a valid checksum are used (u-blox logs mix in binary UBX bytes).
GGA altitude is above mean sea level; field 11 is the geoid separation N the receiver
used, so WGS84 ellipsoid height (NavSatFix.altitude) = MSL + N.

  [1] sentence counts (valid / bad checksum), DTM datum
  [2] GGA epochs: span, gaps (receiver outages), fix quality, satellites, HDOP
  [3] height fields: altitude units, N values, MSL range
  [4] GST: receiver's own 1-sigma lat / lon / alt [m] (-> NavSatFix covariance)
  [5] --gt: matched by UTC second. horizontal error; vertical with ellipsoid = MSL + N
      and with MSL as-is (the wrong one should carry a constant ~N offset on top of
      the receiver error); |error| / GST sigma (is the receiver's sigma honest?)
"""
from __future__ import annotations

import argparse
import math
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

R_EARTH = 6378137.0
FIXQ = {0: "invalid", 1: "single", 2: "DGPS/SBAS", 4: "RTK fixed", 5: "RTK float", 6: "dead reckoning"}


def checksum_ok(s: str) -> bool:
    if not s.startswith("$") or "*" not in s:
        return False
    body, _, cs = s[1:].partition("*")
    x = 0
    for ch in body:
        x ^= ord(ch)
    try:
        return x == int(cs[:2], 16)
    except ValueError:
        return False


def ddmm(v: str, hemi: str) -> float:
    if not v:
        return float("nan")
    d = int(float(v) / 100)
    deg = d + (float(v) - 100 * d) / 60.0
    return -deg if hemi in ("S", "W") else deg


def hms(v: str) -> float:
    return int(v[0:2]) * 3600 + int(v[2:4]) * 60 + float(v[4:])


def read_lines(src: str) -> list[str]:
    if ".zip:" in src:
        z, member = src.split(".zip:", 1)
        with zipfile.ZipFile(Path(z + ".zip").expanduser()) as zf:
            raw = zf.read(member)
    else:
        raw = Path(src).expanduser().read_bytes()
    return raw.decode("ascii", errors="replace").splitlines()


def parse(lines: list[str], date: str | None = None) -> dict:
    """-> counts, bad, datums, gga rows (utc, lat, lon, q, nsat, hdop, msl, N, units), gst {utc: (slat, slon, salt)}."""
    counts, bad, datums = Counter(), 0, Counter()
    day0 = None
    if date:
        day0 = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    gga_raw, gst_raw = [], []
    for ln in lines:
        i = ln.find("$")
        if i < 0:
            continue
        s = ln[i:].strip()
        if not checksum_ok(s):
            bad += 1
            continue
        f = s.split("*")[0].split(",")
        tag = f[0][3:] if f[0].startswith("$G") else f[0][1:]
        counts[f[0]] += 1
        if tag == "GGA" and f[1]:
            gga_raw.append(f)
        elif tag == "GST" and f[1]:
            gst_raw.append(f)
        elif tag == "DTM":
            datums[f[1]] += 1
        elif tag == "RMC" and day0 is None and len(f) > 9 and f[9]:
            d = f[9]
            day0 = datetime(2000 + int(d[4:6]), int(d[2:4]), int(d[0:2]), tzinfo=timezone.utc).timestamp()
        elif tag == "ZDA" and day0 is None and len(f) > 4 and f[4]:
            day0 = datetime(int(f[4]), int(f[3]), int(f[2]), tzinfo=timezone.utc).timestamp()
    if day0 is None:
        raise SystemExit("no date (RMC / ZDA) in the log: pass --date YYYY-MM-DD")
    rows = []
    for f in gga_raw:
        rows.append((day0 + hms(f[1]), ddmm(f[2], f[3]), ddmm(f[4], f[5]), int(f[6] or 0),
                     int(f[7] or 0), float(f[8] or "nan"), float(f[9] or "nan"),
                     float(f[11] or "nan"), (f[10], f[12])))
    gst = {round(day0 + hms(f[1]), 2): (float(f[6] or "nan"), float(f[7] or "nan"), float(f[8] or "nan"))
           for f in gst_raw if len(f) > 8}
    return {"counts": counts, "bad": bad, "datums": datums, "gga": rows, "gst": gst}


def gaps(t: np.ndarray, nominal: float = 1.0) -> list[tuple[float, float]]:
    d = np.diff(t)
    k = np.where(d > 1.5 * nominal)[0]
    return [(float(t[i]), float(d[i])) for i in k]


def pct(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


def report(name: str, P: dict, gt: dict | None) -> None:
    print(f"\n=== {name}")
    c = P["counts"]
    print(f"[1] valid sentences {sum(c.values())}, bad checksum / binary {P['bad']}; "
          f"DTM datum {dict(P['datums']) or '-'}")
    print("    " + "  ".join(f"{k}:{v}" for k, v in sorted(c.items())))
    rows = P["gga"]
    if not rows:
        print("    no GGA"); return
    t = np.array([r[0] for r in rows])
    q = np.array([r[3] for r in rows])
    ns = np.array([r[4] for r in rows])
    hd = np.array([r[5] for r in rows])
    msl = np.array([r[6] for r in rows])
    N = np.array([r[7] for r in rows])
    span = t[-1] - t[0]
    print(f"[2] GGA {t.size} epochs, {datetime.fromtimestamp(t[0], timezone.utc):%H:%M:%S} ~ "
          f"{datetime.fromtimestamp(t[-1], timezone.utc):%H:%M:%S} UTC ({span:.0f} s, "
          f"{t.size / (span + 1) * 100:.1f} % of 1 Hz)")
    g = gaps(t)
    print(f"    gaps > 1.5 s: {len(g)}, missing {sum(d - 1 for _, d in g):.0f} s"
          + ("".join(f"\n      t {a - t[0]:6.0f} s  ({datetime.fromtimestamp(a, timezone.utc):%H:%M:%S})  gap {d:6.1f} s"
                     for a, d in sorted(g, key=lambda x: -x[1])[:8])))
    print("    fix quality: " + ", ".join(f"{k} {FIXQ.get(k, '?')} {v} ({100 * v / q.size:.0f} %)"
                                       for k, v in sorted(Counter(q.tolist()).items())))
    print(f"    satellites median {np.median(ns):.0f} (min {ns.min()}), HDOP median {np.nanmedian(hd):.2f} (p90 {pct(hd[~np.isnan(hd)], 90):.2f})")
    ok = (q > 0) & np.isfinite(msl) & np.isfinite(N) & np.array([np.isfinite(r[1]) for r in rows])
    if (~ok).any():
        print(f"    {int((~ok).sum())} epochs without a position (fix 0 / empty fields) dropped below")
    rows = [r for r, o in zip(rows, ok) if o]
    t, q, msl, N = t[ok], q[ok], msl[ok], N[ok]
    if not rows:
        return
    print(f"[3] units {dict(Counter(r[8] for r in rows))}; N values {dict(Counter(np.round(N, 2).tolist()).most_common(4))}")
    print(f"    MSL median {np.nanmedian(msl):.2f} m, p10 {pct(msl, 10):.2f}, p90 {pct(msl, 90):.2f}, "
          f"min {np.nanmin(msl):.2f}, max {np.nanmax(msl):.2f}")
    sg = np.array([P["gst"].get(round(x, 2), (np.nan,) * 3) for x in t])
    if np.isfinite(sg).any():
        print(f"[4] GST sigma median lat {np.nanmedian(sg[:, 0]):.2f} lon {np.nanmedian(sg[:, 1]):.2f} "
              f"alt {np.nanmedian(sg[:, 2]):.2f} m (p90 alt {pct(sg[np.isfinite(sg[:, 2]), 2], 90):.2f})")
    else:
        print("[4] no GST")
    if gt is None:
        return
    idx = {round(u, 2): i for i, u in enumerate(gt["UTCTime"])}
    m = [(k, idx[round(x, 2)]) for k, x in enumerate(t) if round(x, 2) in idx]
    if not m:
        print("[5] no epoch matches the ground truth"); return
    k, j = map(np.asarray, zip(*m))
    lat0 = math.radians(gt["Latitude"][0])
    dn = np.radians(np.array([rows[i][1] for i in k]) - gt["Latitude"][j]) * R_EARTH
    de = np.radians(np.array([rows[i][2] for i in k]) - gt["Longitude"][j]) * R_EARTH * math.cos(lat0)
    hz = np.hypot(dn, de)
    h_ell = msl[k] + N[k]
    dv_ell = h_ell - gt["H-Ell"][j]
    dv_msl = msl[k] - gt["H-Ell"][j]
    print(f"[5] vs GT: {k.size} matched epochs (GT has {gt['UTCTime'].size})")

    def line(lbl, sel):
        if sel.sum() == 0:
            return
        print(f"    {lbl:<14} n {sel.sum():>4}  horiz med {np.median(hz[sel]):6.2f} p90 {pct(hz[sel], 90):6.2f} | "
              f"vert (MSL+N) med {np.median(dv_ell[sel]):+6.2f} p10~p90 {pct(dv_ell[sel], 10):+6.2f}~{pct(dv_ell[sel], 90):+6.2f} | "
              f"(MSL) med {np.median(dv_msl[sel]):+6.2f}")
    line("all", np.ones(k.size, bool))
    for qq in sorted(set(q[k].tolist())):
        line(f"fix q {qq}", q[k] == qq)
    gq = gt["Q"][j].astype(int)
    for qq in sorted(set(gq.tolist())):
        line(f"GT Q{qq}", gq == qq)
    s = sg[k]
    ok = np.isfinite(s).all(1) & (s[:, :2] > 0).all(1) & (s[:, 2] > 0)
    if ok.any():
        rh = hz[ok] / np.hypot(s[ok, 0], s[ok, 1])
        rv = np.abs(dv_ell[ok]) / s[ok, 2]
        print(f"    |error| / GST sigma: horiz median {np.median(rh):.2f} (p90 {pct(rh, 90):.2f}), "
              f"vert median {np.median(rv):.2f} (p90 {pct(rv, 90):.2f})  (honest 1-sigma: median ~0.8-1.2)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nmea", nargs="+", help="file.nmea or archive.zip:member.nmea")
    ap.add_argument("--gt", type=Path, help="IE ground truth txt (UrbanNav_*_GT_raw.txt)")
    ap.add_argument("--date", help="YYYY-MM-DD if the log has no RMC / ZDA")
    a = ap.parse_args()
    gt = None
    if a.gt:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from urbannav_gt_txt_audit import parse_gt_txt
        gt = parse_gt_txt(a.gt.expanduser().read_text().splitlines())
    for src in a.nmea:
        report(src.split(":")[-1].split("/")[-1], parse(read_lines(src), a.date), gt)


if __name__ == "__main__":
    main()
