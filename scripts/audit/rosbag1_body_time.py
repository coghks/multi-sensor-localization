#!/usr/bin/env python3
"""Body-time audit (G0): time fields inside GNSS/INS messages vs bag record time.

Usage:
    python rosbag1_body_time.py ~/data/urbannav/1/2019-04-28-20-58-02.bag [--timeline | --height]

--timeline: only INSPVAX, as runs of constant (ins_status, position_type, ZUPT) over
            time -> where the reference is RTK / degraded / propagated, where the car stops.
--height:   which height datum each GNSS output uses (ellipsoid vs mean sea level).
            Question: the converted bag shows u-blox fix - ground truth = +11.6 m vertical
            (one sign, not noise). Hypothesis: the two use different datums; then
            (ellipsoid - MSL) = geoid undulation N should explain it.
            [H1] height-like fields of the first message per topic (read names / units)
            [H2] u-blox, same epoch: fix.altitude vs NavPVT height (ellipsoid) / hMSL
            [H3] NovAtel, same epoch: BESTPOS undulation; INSPVAX altitude - BESTPOS altitude
            [H4] u-blox vs INSPVAX at matched UTC: all epochs and RTK fixed only (INS_RTKFIXED / NARROW_INT)
                 (RTK = reference good to cm, so what is left is u-blox error + datum)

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
    if "time_ref.sec" in d:  # sensor_msgs/TimeReference: time_ref = source clock (NMEA -> UTC?)
        return d["time_ref.sec"] + d.get("time_ref.nanosec", 0) * 1e-9, "time_ref (as-is, clock = ?)"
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


POS_TYPE = {0: "NONE", 16: "SINGLE", 19: "PROPAGATED", 50: "NARROW_INT", 52: "INS_SBAS",
            53: "INS_PSRSP", 54: "INS_PSRDIFF", 55: "INS_RTKFLOAT", 56: "INS_RTKFIXED"}
INS_STATUS = {1: "ALIGNING", 2: "HIGH_VARIANCE", 3: "GOOD", 6: "FREE", 7: "ALIGN_COMPLETE"}
ZUPT_BIT = 4


def timeline(bag: Path) -> None:
    rows = []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic.endswith("inspvax")]
        for c, _, raw in r.messages(connections=conns):
            d = flat(r.deserialize(raw, c.msgtype))
            ut, _ = body_utc(d, 0)
            spd = math.hypot(pick(d, "north_velocity"), pick(d, "east_velocity"))
            hstd = math.hypot(pick(d, "latitude_std"), pick(d, "longitude_std"))
            ext = int(pick(d, "extended_status"))
            key = (INS_STATUS.get(int(pick(d, "ins_status")), pick(d, "ins_status")),
                   POS_TYPE.get(int(pick(d, "position_type")), pick(d, "position_type")),
                   "ZUPT" if ext & ZUPT_BIT else "")
            rows.append((ut, key, spd, hstd))
    rows.sort()
    t0 = rows[0][0]
    print(f"INSPVAX timeline, t=0 at {datetime.fromtimestamp(t0, timezone.utc).isoformat()} (UTC)")
    print(f"  {'t_start':>7} {'t_end':>7} {'dur':>5}  {'ins_status':<10} {'position_type':<13} {'zupt':<5}"
          f" {'speed m/s':>13} {'h_std m':>13}")
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1][1] == rows[i][1]:
            j += 1
        sp = [x[2] for x in rows[i:j + 1]]
        hs = [x[3] for x in rows[i:j + 1]]
        k = rows[i][1]
        print(f"  {rows[i][0] - t0:7.0f} {rows[j][0] - t0:7.0f} {j - i + 1:5d}  {k[0]!s:<10} {k[1]!s:<13} {k[2]:<5}"
              f" {min(sp):5.2f}~{max(sp):6.2f} {min(hs):5.2f}~{max(hs):6.2f}")
        i = j + 1
    tot = Counter(x[1][1] for x in rows)
    print("\n  position_type share: " + ", ".join(f"{k} {v / len(rows):.0%}" for k, v in tot.most_common()))
    zs = [x[0] - t0 for x in rows if x[1][2]]
    still = [x[0] - t0 for x in rows if x[2] < 0.05]
    print(f"  ZUPT epochs: {len(zs)}, speed<0.05 m/s epochs: {len(still)}")


HEIGHT_WORDS = ("height", "alt", "undulation", "hmsl", "datum")


def _stats(x) -> str:
    x = np.asarray(x, float)
    if x.size == 0:
        return "n=0"
    return (f"n={x.size:4d}  med {np.median(x):+8.3f}  p10 {np.percentile(x, 10):+8.3f}"
            f"  p90 {np.percentile(x, 90):+8.3f}  min {x.min():+8.3f}  max {x.max():+8.3f}")


def _match(a: dict, b: dict, tol: float = 0.05):
    """Pairs (va, vb) of two {utc: value} dicts whose times agree within tol s."""
    if not a or not b:
        return []
    tb = np.array(sorted(b))
    out = []
    for t, va in a.items():
        i = int(np.clip(np.searchsorted(tb, t), 1, tb.size - 1))
        j = i if abs(tb[i] - t) < abs(tb[i - 1] - t) else i - 1
        if abs(tb[j] - t) <= tol:
            out.append((t, va, b[tb[j]]))
    return out


def height_check(bag: Path) -> None:
    fix, pvt, bp, ins = {}, {}, {}, {}
    first = {}
    with AnyReader([bag]) as r:
        want = ("ublox_node/fix", "navpvt", "bestpos", "inspvax")
        conns = [c for c in r.connections if c.topic.lower().endswith(want)]
        for c, t_rec, raw in r.messages(connections=conns):
            d = flat(r.deserialize(raw, c.msgtype))
            first.setdefault(c.topic, (c.msgtype, d))
            t = c.topic.lower()
            if t.endswith("fix"):  # header = receiver UTC epoch (audit 3.2.1)
                ut = d["header.stamp.sec"] + d["header.stamp.nanosec"] * 1e-9
                fix[round(ut, 2)] = pick(d, "altitude")
                continue
            ut, _ = body_utc(d, t_rec / 1e9)
            if ut is None:
                continue
            ut = round(ut, 2)
            if t.endswith("navpvt"):
                pvt[ut] = (pick(d, "height") / 1e3, pick(d, "hMSL") / 1e3)
            elif t.endswith("bestpos"):
                bp[ut] = (pick(d, "altitude"), pick(d, "undulation"))
            else:
                ptype = d.get("position_type")
                ptype = POS_TYPE.get(int(ptype), ptype) if isinstance(ptype, (int, np.integer)) else str(ptype)
                ins[ut] = (pick(d, "altitude"), ptype)

    print("[H1] height-like fields, first message per topic")
    for topic, (mt, d) in sorted(first.items()):
        print(f"  {topic}  ({mt})")
        for k, v in d.items():
            if any(w in k.split(".")[-1].lower() for w in HEIGHT_WORDS) and not k.split(".")[-1].isupper():
                print(f"      {k:<36} {v}")

    print("\n[H2] u-blox, same epoch [m]")
    m = _match(fix, pvt)
    print(f"  fix.altitude - NavPVT.height     {_stats([f - p[0] for _, f, p in m])}")
    print(f"  fix.altitude - NavPVT.hMSL       {_stats([f - p[1] for _, f, p in m])}")
    print(f"  NavPVT height - hMSL  (u-blox N) {_stats([p[0] - p[1] for p in pvt.values()])}")

    print("\n[H3] NovAtel, same epoch [m]")
    print(f"  BESTPOS undulation (NovAtel N)   {_stats([b[1] for b in bp.values() if b[1] is not None])}")
    m = _match(ins, bp)
    print(f"  INSPVAX alt - BESTPOS alt        {_stats([i[0] - b[0] for _, i, b in m])}")

    print("\n[H4] u-blox - INSPVAX altitude at matched UTC [m]")
    m = _match(pvt, ins)
    rtk = [x for x in m if any(k in str(x[2][1]) for k in ("RTKFIXED", "NARROW_INT"))]
    for label, sel in (("all", m), ("RTK fixed", rtk)):
        print(f"  {label:<13} height - alt  {_stats([p[0] - i[0] for _, p, i in sel])}")
        print(f"  {'':<13} hMSL   - alt  {_stats([p[1] - i[0] for _, p, i in sel])}")
    print("  read: the row whose RTK median is ~0 names the datum INSPVAX uses;"
          " the other row then differs by ~N.")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    bag = Path(args[0]).expanduser().resolve()
    if "--timeline" in sys.argv:
        return timeline(bag)
    if "--height" in sys.argv:
        return height_check(bag)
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
