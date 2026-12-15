#!/usr/bin/env python3
"""ROS 1 bag inventory (G0): topics, types, counts, time ranges, stamp quality, clock domain.

Usage:
    python rosbag1_inventory.py ~/data/urbannav/1/2019-04-28-20-58-02.bag [--skip /camera/image_color ...]

No ROS install needed (pure-python `rosbags`). Reads every message once (disk-bound:
a 40 GB bag takes minutes). Header stamps are read straight from the serialized
bytes (std_msgs/Header = uint32 seq, uint32 sec, uint32 nsec, string frame_id), so
large messages are not deserialized.

Per topic:
  bag_*      : record time (when rosbag received it, ROS clock)
  hdr_*      : header.stamp (sensor/driver time) -- dt stats, reversals, dups, gaps
  off_*      : header.stamp - record time [ms]. Small negative & stable -> header is
               ROS time (minus latency). Large / constant offset -> another clock
               domain (e.g. GPS time = UTC + 18 s). Growing -> clock drift.
Also: first frame_id, PointCloud2 fields of the first cloud, common time span.
Writes <bag>.inventory.csv next to the bag.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitti_ts_audit import nonadjacent_dups  # noqa: E402

PC2 = "sensor_msgs/msg/PointCloud2"
PF_TYPES = {1: "INT8", 2: "UINT8", 3: "INT16", 4: "UINT16", 5: "INT32", 6: "UINT32",
            7: "FLOAT32", 8: "FLOAT64"}


def has_header(msgdef: str) -> bool:
    for line in msgdef.splitlines():
        line = line.split("#")[0].strip()
        if line:
            return line.split()[0] in ("Header", "std_msgs/Header")
    return False


def parse_header(raw: bytes) -> tuple[int, str]:
    sec, nsec = np.frombuffer(raw, dtype="<u4", count=2, offset=4)
    n = int(np.frombuffer(raw, dtype="<u4", count=1, offset=12)[0])
    return int(sec) * 1_000_000_000 + int(nsec), raw[16:16 + n].decode(errors="replace")


def stats(name: str, t: np.ndarray) -> dict:
    if t.size < 2:
        return {}
    dt = np.diff(t) / 1e6  # ms
    med = float(np.median(dt))
    pairs = nonadjacent_dups(t)
    return {
        f"{name}_t0": pd.Timestamp(int(t[0])).isoformat(),
        f"{name}_dur_s": (t[-1] - t[0]) / 1e9,
        f"{name}_rate_hz": 1e3 / med if med > 0 else np.nan,
        f"{name}_dt_med_ms": med,
        f"{name}_dt_p01_ms": float(np.percentile(dt, 1)),
        f"{name}_dt_p99_ms": float(np.percentile(dt, 99)),
        f"{name}_jitter_ms": float(np.std(dt)),
        f"{name}_reverse": int(np.sum(dt < 0)),
        f"{name}_dup": int(np.sum(dt == 0)),
        f"{name}_nonadj_dup_rows": len({j for _, j in pairs}),
        f"{name}_gaps": int(np.sum(dt > 1.5 * med)) if med > 0 else 0,
        f"{name}_max_gap_ms": float(dt.max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", type=Path)
    ap.add_argument("--skip", nargs="*", default=[], help="topics to count only (no stamp read)")
    a = ap.parse_args()
    bag = a.bag.expanduser().resolve()
    ts = get_typestore(Stores.ROS1_NOETIC)

    with Reader(bag) as r:
        print(f"bag: {bag.name}  ({bag.stat().st_size / 2**30:.2f} GiB)")
        print(f"bag span: {pd.Timestamp(r.start_time).isoformat()} ~ "
              f"{pd.Timestamp(r.end_time).isoformat()}  ({(r.end_time - r.start_time) / 1e9:.1f} s)\n")

        conns = {c.id: c for c in r.connections}
        hdr = {cid: has_header(c.msgdef.data) for cid, c in conns.items()}
        rec, stamp, frame, fields = {}, {}, {}, {}
        for c, t_rec, raw in r.messages():
            topic = c.topic
            rec.setdefault(topic, []).append(t_rec)
            if topic in a.skip:
                continue
            if hdr[c.id]:
                s, f = parse_header(raw)
                stamp.setdefault(topic, []).append(s)
                frame.setdefault(topic, f)
            if c.msgtype == PC2 and topic not in fields:
                m = ts.deserialize_ros1(raw, c.msgtype)
                fields[topic] = [(f.name, PF_TYPES.get(f.datatype, f.datatype), f.offset) for f in m.fields]
                fields[topic + ":meta"] = (m.height, m.width, m.point_step, m.is_dense)

    types = {}
    for c in conns.values():
        types.setdefault(c.topic, c.msgtype)
    rows = []
    for topic in sorted(rec):
        tr = np.array(rec[topic], dtype=np.int64)
        row = {"topic": topic, "type": types[topic], "n": tr.size, "frame_id": frame.get(topic, "")}
        row.update(stats("bag", tr))
        if topic in stamp:
            th = np.array(stamp[topic], dtype=np.int64)
            row.update(stats("hdr", th))
            off = (th - tr) / 1e6
            row.update({"off_med_ms": float(np.median(off)), "off_min_ms": float(off.min()),
                        "off_max_ms": float(off.max()),
                        # drift: offset change between first and last 10 % of messages
                        "off_drift_ms": float(np.median(off[-max(1, off.size // 10):])
                                              - np.median(off[:max(1, off.size // 10)]))})
        rows.append(row)
    df = pd.DataFrame(rows)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    show = lambda cols: print(df[[c for c in cols if c in df]].round(3).to_string(index=False) + "\n")  # noqa: E731
    print("[1] topics");  show(["topic", "type", "n", "frame_id", "bag_rate_hz", "bag_dur_s"])
    print("[2] header stamp quality")
    show(["topic", "hdr_rate_hz", "hdr_dt_med_ms", "hdr_dt_p01_ms", "hdr_dt_p99_ms", "hdr_jitter_ms",
          "hdr_reverse", "hdr_dup", "hdr_nonadj_dup_rows", "hdr_gaps", "hdr_max_gap_ms"])
    print("[3] clock domain: header.stamp - record time [ms]")
    show(["topic", "hdr_t0", "off_med_ms", "off_min_ms", "off_max_ms", "off_drift_ms"])

    print("[4] common span (header stamps, topics with header)")
    ends = {t: (np.min(stamp[t]), np.max(stamp[t])) for t in stamp}
    if ends:
        lo = max(v[0] for v in ends.values()); hi = min(v[1] for v in ends.values())
        late = max(ends, key=lambda t: ends[t][0]); early = min(ends, key=lambda t: ends[t][1])
        print(f"    {pd.Timestamp(int(lo)).isoformat()} ~ {pd.Timestamp(int(hi)).isoformat()}  "
              f"({(hi - lo) / 1e9:.1f} s)  start limited by {late}, end by {early}")
        if hi < lo:
            print("    !! NO OVERLAP -> topics are in different clock domains (see [3])")
        print("    (a topic in another clock domain makes this meaningless -> check [3] first)\n")

    print("[5] PointCloud2 fields (first message)")
    for k, v in fields.items():
        if not k.endswith(":meta"):
            h, w, step, dense = fields[k + ":meta"]
            print(f"    {k}: height {h}, width {w}, point_step {step}, is_dense {dense}")
            for name, typ, off in v:
                print(f"        {name:<12} {typ:<8} offset {off}")

    out = bag.with_suffix(".inventory.csv")
    df.to_csv(out, index=False)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
