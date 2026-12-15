#!/usr/bin/env python3
"""Per-topic timing of a converted ROS 2 bag: rate, dt, stamp order, arrival latency.

    python scripts/tools/stamp_stats.py ~/data/bags/urbannav_mu1 [--csv out.csv]

  stamp  = header.stamp (when the measurement is valid, host clock)
  bag    = bag receive time (ROS 1 record time = when it reached the recording PC)
  latency = bag - stamp. > 0: arrived after its epoch. < 0: stamped in the future
            (wrong clock offset, or stamp = end of an interval).
  back   = messages whose stamp is earlier than the previous one on the same topic
           (in bag order) -> the buffer must accept out-of-order inserts.
Only the header is read (CDR bytes 4..12), so large clouds are not deserialized.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

SKIP = {"/tf_static", "/tf"}


def header_ns(raw: bytes) -> int:
    little = raw[1] == 1  # CDR encapsulation: 0x0001 = little endian
    sec, nsec = struct.unpack("<iI" if little else ">iI", raw[4:12])
    return sec * 1_000_000_000 + nsec


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--csv", help="write topic,bag_ns,stamp_ns per message")
    a = ap.parse_args()

    data: dict[str, list[tuple[int, int]]] = {}
    with AnyReader([Path(a.bag).expanduser()]) as r:
        conns = [c for c in r.connections if c.topic not in SKIP]
        for c, t_bag, raw in r.messages(connections=conns):
            data.setdefault(c.topic, []).append((t_bag, header_ns(raw)))

    t0 = min(v[0][0] for v in data.values())
    print(f"{'topic':24s} {'n':>7s} {'Hz':>7s} | {'dt med':>8s} {'dt min':>8s} {'dt max':>8s} {'back':>5s} {'dup':>5s}"
          f" | {'lat min':>8s} {'p50':>8s} {'p95':>8s} {'max':>8s}  [ms, dt/lat]")
    for topic in sorted(data):
        b, s = (np.array(x, dtype=np.int64) for x in zip(*data[topic]))
        dt = np.diff(s) / 1e6                      # stamp dt in bag order, ms
        lat = (b - s) / 1e6
        ss = np.sort(s)
        dts = np.diff(ss) / 1e6                    # dt of sorted stamps
        span = (ss[-1] - ss[0]) / 1e9
        hz = (len(s) - 1) / span if span > 0 else float("nan")
        print(f"{topic:24s} {len(s):7d} {hz:7.2f} | {np.median(dts):8.2f} {dts.min():8.2f} {dts.max():8.2f}"
              f" {int((dt < 0).sum()):5d} {int((dts == 0).sum()):5d}"
              f" | {lat.min():8.1f} {pct(lat, 50):8.1f} {pct(lat, 95):8.1f} {lat.max():8.1f}")
        big = np.flatnonzero(dts > 5 * np.median(dts))
        if len(big):
            gaps = ", ".join(f"t={(ss[i] - t0) / 1e9:.1f}s:{dts[i] / 1e3:.2f}s" for i in big[:5])
            print(f"{'':24s} gaps > 5x median: {len(big)} ({gaps}{' ...' if len(big) > 5 else ''})")
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("topic,bag_ns,stamp_ns\n")
            for topic, rows in data.items():
                f.writelines(f"{topic},{bn},{sn}\n" for bn, sn in rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
