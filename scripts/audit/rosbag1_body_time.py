#!/usr/bin/env python3
"""Body-time audit (G0): time fields inside GNSS/INS messages vs bag record time.

Usage:
    python rosbag1_body_time.py ~/data/urbannav/1/2019-04-28-20-58-02.bag

novatel_msgs / ublox_msgs carry their time in the message body (GPS week + seconds,
iTOW, UTC date fields), not in std_msgs/Header. Custom types are decoded with the
message definitions stored in the bag (rosbags AnyReader), so no ROS packages needed.

Prints
  [1] first message of each topic (field names / units / status flags -> read these)
  [2] per topic: body time -> UTC, offset  record_time - body_utc  [ms]
      (host clock minus true time, plus delivery latency; constant = clock offset)
  [3] GPS-UTC leap second check from NavPVT (iTOW vs UTC date fields)
  [4] status / type fields: value counts (quality flags of the reference trajectory)
  [5] position source check: every lat/lon topic vs INSPVAX. Time = body UTC, else
      header.stamp. A time shift is searched (-5..+5 s) to minimise the median
      horizontal distance -> best shift = that topic's clock offset vs INSPVAX UTC,
      residual distance = same source (cm) or different receiver (m).
      CAVEAT: an along-track position bias is indistinguishable from a time shift
      (1 m bias at 5 m/s = 0.2 s). Trust the shift only where it agrees with [2].
"""
import dataclasses
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

GPS_EPOCH = 315964800  # 1980-01-06 in unix seconds
LEAP = 18              # GPS - UTC in 2019-2021
WEEK = 604800
HEAVY = {"sensor_msgs/msg/Image", "sensor_msgs/msg/PointCloud2", "sensor_msgs/msg/Imu"}


def flat(obj, prefix=""):
    """Dataclass message -> {dotted.name: value} (arrays summarized)."""
    out = {}
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if f.name == "__msgtype__":
                continue
            out.update(flat(getattr(obj, f.name), f"{prefix}{f.name}."))
    elif isinstance(obj, (list, tuple)):
        out[prefix[:-1]] = f"<list len {len(obj)}>"
        if obj and dataclasses.is_dataclass(obj[0]):
            out.update(flat(obj[0], f"{prefix}[0]."))
    elif isinstance(obj, np.ndarray):
        out[prefix[:-1]] = obj if obj.size <= 9 else f"<array {obj.dtype} {obj.shape}>"
    else:
        out[prefix[:-1]] = obj
    return out


def pick(d: dict, *keys):
    """First value whose dotted name ends with one of keys (case-insensitive)."""
    for k in keys:
        for name, v in d.items():
            if name.lower().endswith(k.lower()) and isinstance(v, (int, float, np.integer, np.floating)):
                return float(v)
    return None


def body_utc(d: dict, rec_unix: float):
    """Return (utc_unix, how) from body fields, or (None, reason)."""
    week = pick(d, "gps_week", "week")
    sow = pick(d, "gps_week_seconds", "gps_seconds", "week_seconds", "seconds")
    if week is not None and sow is not None:
        if sow > WEEK:  # milliseconds
            sow /= 1000.0
        return GPS_EPOCH + week * WEEK + sow - LEAP, "gps_week+sow"
    y, mo, dd = pick(d, "year"), pick(d, "month"), pick(d, "day")
    h, mi, s = pick(d, "hour"), pick(d, "min"), pick(d, "sec")
    if None not in (y, mo, dd, h, mi, s) and y > 2000:
        nano = pick(d, "nano") or 0.0
        t = datetime(int(y), int(mo), int(dd), int(h), int(mi), int(s), tzinfo=timezone.utc).timestamp()
        return t + nano * 1e-9, "utc date fields"
    itow = pick(d, "iTOW", "itow")
    if itow is not None:  # week from record time (host clock is only seconds off)
        wk = math.floor((rec_unix + LEAP - GPS_EPOCH) / WEEK)
        return GPS_EPOCH + wk * WEEK + itow / 1000.0 - LEAP, "iTOW (+week from record time)"
    return None, "no time field found"


def latlon(d: dict):
    lat, lon = pick(d, "latitude", "lat"), pick(d, "longitude", "lon")
    if lat is None or lon is None:
        return None
    if abs(lat) > 90:  # ublox 1e-7 deg integers
        lat, lon = lat * 1e-7, lon * 1e-7
    return lat, lon


def horiz_m(a, b):
    r = 6378137.0
    dlat = math.radians(b[0] - a[0])
    dlon = math.radians(b[1] - a[1]) * math.cos(math.radians(a[0]))
    return r * math.hypot(dlat, dlon)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bag = Path(sys.argv[1]).expanduser().resolve()
    first, rows, status, pos = {}, {}, {}, {}
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.msgtype not in HEAVY]
        for c, t_rec, raw in r.messages(connections=conns):
            d = flat(r.deserialize(raw, c.msgtype))
            first.setdefault(c.topic, (c.msgtype, d))
            rec = t_rec / 1e9
            ut, how = body_utc(d, rec)
            rows.setdefault(c.topic, {"how": how, "rec": [], "utc": []})
            if ut is not None:
                rows[c.topic]["rec"].append(rec)
                rows[c.topic]["utc"].append(ut)
            for name, v in d.items():
                leaf = name.split(".")[-1]
                if leaf.isupper():  # message constants (STATUS_FIX, ...)
                    continue
                leaf = leaf.lower()
                if ("status" in leaf or leaf.endswith("type")) and isinstance(v, (int, str, np.integer)):
                    status.setdefault(c.topic, {}).setdefault(name, Counter())[str(v)] += 1
            ll = latlon(d)
            if ll is not None:
                hs, hn = d.get("header.stamp.sec"), d.get("header.stamp.nanosec")
                tq = ut if ut is not None else (hs + hn * 1e-9 if hs is not None else rec)
                pos.setdefault(c.topic, []).append((tq, ll))

    print("[1] first message per topic")
    for topic, (mt, d) in sorted(first.items()):
        print(f"\n  {topic}  ({mt})")
        for k, v in d.items():
            print(f"      {k:<42} {v}")

    print("\n[2] body time vs record time  (offset = record - body_utc, ms)")
    print(f"  {'topic':<30} {'time source':<32} {'n':>5} {'off_med':>9} {'off_min':>9} {'off_max':>9} {'drift':>7} {'dt_med_ms':>9}")
    for topic, v in sorted(rows.items()):
        if not v["utc"]:
            print(f"  {topic:<30} {v['how']:<32}")
            continue
        rec, ut = np.array(v["rec"]), np.array(v["utc"])
        off = (rec - ut) * 1e3
        k = max(1, off.size // 10)
        dt = np.diff(ut) * 1e3 if ut.size > 1 else np.array([np.nan])
        print(f"  {topic:<30} {v['how']:<32} {off.size:>5} {np.median(off):>9.1f} {off.min():>9.1f} "
              f"{off.max():>9.1f} {np.median(off[-k:]) - np.median(off[:k]):>7.1f} {np.median(dt):>9.1f}")

    print("\n[3] GPS-UTC leap second check (NavPVT: iTOW vs UTC date fields)")
    for topic, (mt, d) in first.items():
        if mt.endswith("NavPVT"):
            itow = pick(d, "iTOW")
            utc, _ = body_utc({k: v for k, v in d.items() if "itow" not in k.lower()}, 0)
            if itow is not None and utc is not None:
                tow_utc = (utc - GPS_EPOCH) % WEEK
                print(f"  {topic}: iTOW {itow / 1000:.3f} s, UTC-derived TOW {tow_utc:.3f} s "
                      f"-> GPS - UTC = {(itow / 1000 - tow_utc) % WEEK:.3f} s")

    print("\n[4] status / type fields (value: count)")
    for topic, fields in sorted(status.items()):
        for name, cnt in fields.items():
            print(f"  {topic}  {name}: {dict(cnt.most_common(6))}")

    print("\n[5] position source vs INSPVAX (time-shift search)")
    ref_t = next((t for t in pos if "inspvax" in t), None)
    if ref_t is None:
        print("  no INSPVAX position")
        return
    rt = np.array([p[0] for p in pos[ref_t]])
    rlat = np.array([p[1][0] for p in pos[ref_t]])
    rlon = np.array([p[1][1] for p in pos[ref_t]])
    shifts = np.arange(-5.0, 5.0001, 0.05)
    print(f"  {'topic':<28} {'time':<10} {'n':>5} {'best shift s':>12} {'median m':>9} {'p95 m':>8} {'median@0 m':>10}")
    for topic, pts in sorted(pos.items()):
        if topic == ref_t:
            continue
        tq = np.array([p[0] for p in pts])
        ll = np.array([p[1] for p in pts])
        src = "body" if rows.get(topic, {}).get("utc") else "header"
        res = []
        for sh in shifts:
            t = tq - sh  # topic time minus shift -> INSPVAX UTC
            ok = (t > rt[0]) & (t < rt[-1])
            if ok.sum() < 10:
                res.append((np.inf, None)); continue
            la, lo = np.interp(t[ok], rt, rlat), np.interp(t[ok], rt, rlon)
            dist = [horiz_m((a, b), tuple(x)) for a, b, x in zip(la, lo, ll[ok])]
            res.append((float(np.median(dist)), dist))
        i = int(np.argmin([r[0] for r in res]))
        i0 = int(np.argmin(np.abs(shifts)))
        if res[i][1] is None:
            print(f"  {topic:<28} no overlap"); continue
        print(f"  {topic:<28} {src:<10} {len(res[i][1]):>5} {shifts[i]:>+12.2f} {res[i][0]:>9.2f} "
              f"{np.percentile(res[i][1], 95):>8.2f} {res[i0][0]:>10.2f}")
    print("  best shift = topic clock - INSPVAX UTC (host-clock topics should show ~ the [2] offset)")
    print("  caveat: along-track position bias also looks like a shift (1 m at 5 m/s = 0.2 s)")

if __name__ == "__main__":
    main()
