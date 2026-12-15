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


def jitter(dts: np.ndarray, ss: np.ndarray) -> None:
    """Is the dt spread stamp jitter (samples on a clean grid, stamps scattered) or real
    gaps (samples missing)?"""
    T = np.median(dts)
    r = dts / T
    edges = [0, 0.5, 0.9, 1.1, 1.5, 2.5, np.inf]
    h = np.histogram(r, bins=edges)[0]
    labels = ["<0.5T", "0.5-0.9T", "0.9-1.1T", "1.1-1.5T", "1.5-2.5T(drop 1?)", ">2.5T"]
    print(f"{'':24s} dt/T: " + "  ".join(f"{l} {n} ({100 * n / len(r):.2f}%)" for l, n in zip(labels, h)))
    # Compensating pairs: one stamp late/early -> dt_i off, dt_i + dt_i+1 ~ 2T.
    off = np.flatnonzero(np.abs(r[:-1] - 1) > 0.1)
    pair = np.abs((dts[off] + dts[off + 1]) / T - 2) < 0.1
    print(f"{'':24s} off-grid dt (|dt/T-1|>0.1): {len(off)}, of which dt_i+dt_i+1 = 2T+-10%"
          f" (one stamp displaced): {int(pair.sum())}")
    # Slot index by accumulating rounded dt (a global round wraps once the clocks
    # drift more than T/2), then a straight-line fit slot -> stamp.
    k = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(r)).astype(np.int64))])
    A = np.vstack([k, np.ones_like(k)]).T.astype(float)
    y = (ss - ss[0]).astype(float)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = (y - A @ coef) / 1e6
    print(f"{'':24s} line fit: period {coef[0] / 1e6:.6f} ms, missing slots {int(k[-1] + 1 - len(ss))},"
          f" residual std {res.std():.3f} ms, max {np.abs(res).max():.3f} ms (global: includes drift)")
    # Local jitter: same fit in 10 s windows -> removes slow host-clock drift.
    w = max(10, int(round(10e9 / (T * 1e6))))
    loc = []
    for i in range(0, len(k) - w, w):
        kk, yy = k[i:i + w].astype(float), y[i:i + w]
        c = np.polyfit(kk, yy, 1)
        loc.append((yy - np.polyval(c, kk)) / 1e6)
    if loc:
        loc = np.concatenate(loc)
        print(f"{'':24s} 10 s windows: residual std {loc.std():.3f} ms, |res| p99"
              f" {np.percentile(np.abs(loc), 99):.3f} ms, max {np.abs(loc).max():.3f} ms")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--csv", help="write topic,bag_ns,stamp_ns per message")
    ap.add_argument("--topics", nargs="+", help="only these topics")
    ap.add_argument("--jitter", action="store_true",
                    help="dt histogram vs median period, and stamp - (linear fit) residual")
    a = ap.parse_args()

    data: dict[str, list[tuple[int, int]]] = {}
    with AnyReader([Path(a.bag).expanduser()]) as r:
        conns = [c for c in r.connections if c.topic not in SKIP
                 and (not a.topics or c.topic in a.topics)]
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
        if a.jitter:
            jitter(dts, ss)
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("topic,bag_ns,stamp_ns\n")
            for topic, rows in data.items():
                f.writelines(f"{topic},{bn},{sn}\n" for bn, sn in rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
