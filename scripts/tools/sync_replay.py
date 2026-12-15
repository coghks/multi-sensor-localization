#!/usr/bin/env python3
"""Run the fixed-lag Synchronizer over a converted bag in arrival order.

    python scripts/tools/sync_replay.py ~/data/bags/urbannav_20190428 config/urbannav_20190428.yaml
    python scripts/tools/sync_replay.py ~/data/bags/urbannav_mu1 config/urbannav_mu1.yaml --gnss-delay-ms 150

--gnss-delay-ms adds a receive delay to GNSS arrival (MU1 has none recorded).
--lag-ms overrides config sync.lag_s.
Reports: released / dropped per sensor, IMU window status, stamp-order check,
estimator lag behind arrival time, and the forward-prediction span.
"""
import argparse
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy.sync import Synchronizer  # noqa: E402

MS = 1_000_000


def header_ns(raw: bytes) -> int:
    sec, nsec = struct.unpack("<iI" if raw[1] == 1 else ">iI", raw[4:12])
    return sec * 1_000_000_000 + nsec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("--lag-ms", type=float)
    ap.add_argument("--gnss-delay-ms", type=float, default=0.0)
    ap.add_argument("--slowest", type=int, default=0, help="list the N latest releases")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    sc = cfg["sync"]
    lag = int((a.lag_ms * MS) if a.lag_ms is not None else sc["lag_s"] * 1e9)
    period = int(cfg.get("lidar_period_s", 0.1) * 1e9)
    lidar_end = cfg.get("lidar_stamp", "start") == "end"

    with AnyReader([Path(a.bag).expanduser()]) as r:
        conns = [c for c in r.connections if c.topic in ("/imu/data", "/gnss/fix", "/lidar/points")]
        msgs = [(c.topic, tb, header_ns(raw)) for c, tb, raw in r.messages(connections=conns)]
    d = int(a.gnss_delay_ms * MS)
    if d:   # re-sort: delayed GNSS arrives later
        msgs = sorted(((tp, tb + d if tp == "/gnss/fix" else tb, s) for tp, tb, s in msgs),
                      key=lambda m: m[1])

    s = Synchronizer(lag, int(sc["imu_horizon_s"] * 1e9), int(sc["imu_max_gap_s"] * 1e9))
    status = Counter()
    behind, pred, refs, rows = [], [], [], []
    t0 = msgs[0][1]
    max_pending = 0
    t_wall = time.perf_counter()
    for topic, tb, st in msgs:
        if topic == "/imu/data":
            s.push_imu(st, None)
        elif topic == "/gnss/fix":
            s.push("gnss", st, t_arrival_ns=tb)
        else:
            s.push("lidar", st if lidar_end else st + period, t_arrival_ns=tb)
        max_pending = max(max_pending, s.pending)
        for ev in s.poll(tb):
            status[(ev.measurement.kind, ev.status.value)] += 1
            refs.append(ev.measurement.t_ref)
            behind.append((tb - ev.measurement.t_ref) / MS)
            m = ev.measurement
            rows.append(((tb - m.t_ref) / MS, m.kind, (m.t_ref - t0) / 1e9,
                         ((tb - m.t_arrival) / MS) if m.t_arrival else float("nan"),
                         (m.t_ref - ev.t_prev) / MS, topic))
            if s.imu.newest is not None:
                pred.append((s.imu.newest - s.t_filter) / MS)
    t_wall = time.perf_counter() - t_wall

    print(f"lag {lag / MS:.0f} ms, gnss extra delay {a.gnss_delay_ms:.0f} ms,"
          f" lidar ref = scan end ({'stamp' if lidar_end else 'stamp + period'})")
    for kind in ("gnss", "lidar", "propagate"):
        rel = {k[1]: v for k, v in status.items() if k[0] == kind}
        print(f"  {kind:6s} released {sum(rel.values()):5d} {rel}  dropped {s.dropped.get(kind, 0)}")
    ok = all(b >= a_ for a_, b in zip(refs, refs[1:]))
    print(f"  released in stamp order: {ok}; still queued at end: {s.pending}; max queued: {max_pending}")
    b, p = np.array(behind), np.array(pred)
    print(f"  arrival - released ref: p50 {np.median(b):.1f} / p95 {np.percentile(b, 95):.1f} / max {b.max():.1f} ms"
          f"   (>= lag by construction)")
    print(f"  forward prediction span (newest IMU - filter time): p50 {np.median(p):.1f} / max {p.max():.1f} ms")
    for r_ in sorted(rows, reverse=True)[:a.slowest]:
        print(f"    release - ref {r_[0]:7.1f} ms  {r_[1]:9s} ref t={r_[2]:8.3f} s  release - arrival"
              f" {r_[3]:7.1f} ms  window {r_[4]:6.1f} ms  (poll triggered by {r_[5]})")
    print(f"  wall time {t_wall:.2f} s for {len(msgs)} messages")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
