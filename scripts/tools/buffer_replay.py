#!/usr/bin/env python3
"""Replay a converted bag in arrival (bag-time) order through an IMU TimeBuffer and ask,
at the moment each GNSS fix / LiDAR scan arrives, whether the IMU history already
covers it.

    python scripts/tools/buffer_replay.py ~/data/bags/urbannav_mu1 config/urbannav_mu1.yaml

  GNSS  : query(stamp)
  LiDAR : window(scan start, scan end), from config lidar_stamp / lidar_period_s
Status counts tell what the synchronizer has to do:
  OK      -> process on arrival
  NOT_YET -> IMU has not reached the stamp yet: must wait (how long is printed)
  TOO_OLD -> horizon too short;  GAP -> IMU hole inside the needed interval
"""
import argparse
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy.time_buffer import Status, TimeBuffer  # noqa: E402

MS = 1_000_000


def header_ns(raw: bytes) -> int:
    sec, nsec = struct.unpack("<iI" if raw[1] == 1 else ">iI", raw[4:12])
    return sec * 1_000_000_000 + nsec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("--horizon-ms", type=float, default=1000)
    ap.add_argument("--max-gap-ms", type=float, default=20.0,
                    help="IMU hole allowed inside an interval (MU1 has 10.2 ms holes)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    period = int(cfg.get("lidar_period_s", 0.1) * 1e9)
    lidar_end = cfg.get("lidar_stamp", "start") == "end"

    with AnyReader([Path(a.bag).expanduser()]) as r:
        conns = [c for c in r.connections if c.topic in ("/imu/data", "/gnss/fix", "/lidar/points")]
        msgs = list((c.topic, tb, header_ns(raw)) for c, tb, raw in
                    r.messages(connections=conns))
    imu_t = np.array([s for tp, _, s in msgs if tp == "/imu/data"])
    T = int(np.median(np.diff(imu_t)))
    gap = int(a.max_gap_ms * MS)
    buf = TimeBuffer(int(a.horizon_ms * MS), gap)
    print(f"IMU period {T / MS:.2f} ms, max_gap {gap / MS:.1f} ms, horizon {a.horizon_ms:.0f} ms,"
          f" lidar stamp = scan {'end' if lidar_end else 'start'}")

    stats = {"/gnss/fix": Counter(), "/lidar/points": Counter()}
    wait = {"/gnss/fix": [], "/lidar/points": []}   # needed - newest IMU at arrival, ms
    # Cross-sensor order: measurement reference time (GNSS stamp, LiDAR scan end) vs
    # arrival. Processing on arrival -> out-of-sequence (OOSM) when a measurement is
    # older than one already processed from the other sensor.
    seen_max = {"/gnss/fix": -1, "/lidar/points": -1}
    oosm = {"/gnss/fix": [], "/lidar/points": []}
    lag = {"/gnss/fix": [], "/lidar/points": []}    # arrival - reference time, ms
    for topic, tb, s in msgs:                       # bag order = arrival order
        if topic == "/imu/data":
            buf.push(s, np.zeros(6))
            continue
        if topic == "/gnss/fix":
            need = s
            st = buf.query(s)[0]
        else:
            t0, t1 = (s - period, s) if lidar_end else (s, s + period)
            need = t1
            st = buf.window(t0, t1)[0]
        stats[topic][st] += 1
        other = "/lidar/points" if topic == "/gnss/fix" else "/gnss/fix"
        if seen_max[other] > need:
            oosm[topic].append((seen_max[other] - need) / MS)
        seen_max[topic] = max(seen_max[topic], need)
        lag[topic].append((tb - need) / MS)
        if st is Status.NOT_YET and buf.newest is not None:
            wait[topic].append((need - buf.newest) / MS)
    for topic, c in stats.items():
        n = sum(c.values())
        line = "  ".join(f"{k.value} {v} ({100 * v / n:.1f}%)" for k, v in c.most_common())
        print(f"{topic:14s} n={n:5d}  {line}")
        if wait[topic]:
            w = np.array(wait[topic])
            print(f"{'':14s} NOT_YET: stamp ahead of newest IMU by p50 {np.median(w):.1f} /"
                  f" p95 {np.percentile(w, 95):.1f} / max {w.max():.1f} ms")
    print(f"IMU rejected (out of order): {buf.rejected}")
    print("cross-sensor order (reference = GNSS stamp / LiDAR scan end):")
    for topic in stats:
        L, o = np.array(lag[topic]), np.array(oosm[topic])
        if not len(L):
            continue
        print(f"  {topic:14s} arrival - ref p50 {np.median(L):6.1f} / p95 {np.percentile(L, 95):6.1f}"
              f" / max {L.max():6.1f} ms;  out-of-sequence on arrival {len(o)} ({100 * len(o) / len(L):.1f}%)"
              + (f", older by p50 {np.median(o):.1f} / max {o.max():.1f} ms" if len(o) else ""))
    need_lag = max(max(v) for v in lag.values() if v)
    print(f"  fixed lag that removes all OOSM: >= {need_lag:.1f} ms (max arrival - ref)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
