#!/usr/bin/env python3
"""KITTI Raw timestamp audit (G0).

Usage:
    python kitti_ts_audit.py ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_extract
    python kitti_ts_audit.py ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync

Walks every */timestamps*.txt under the drive dir and prints per-sensor stats:
count, time range, mean rate, dt percentiles, jitter, duplicates, reversals,
gaps (dt > 1.5 x median), and non-adjacent duplicates.

Non-adjacent duplicate: a stamp within NEAR_DUP_NS of an earlier stamp that is
*not* its immediate predecessor (e.g. OXTS buffer re-send, report 2.2). These
pass the plain `dup` (dt == 0) check. For oxts/, the data line is compared too:
`nonadj_dup_same` = identical values (true re-record), `nonadj_dup_diff` =
different values (late valid sample, keep it).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_ts(path: Path) -> np.ndarray:
    """Return timestamps as int64 nanoseconds since epoch."""
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    # KITTI format: 'YYYY-MM-DD HH:MM:SS.fffffffff' (ns precision)
    return pd.to_datetime(lines, format="%Y-%m-%d %H:%M:%S.%f").asi8


NEAR_DUP_NS = 1_000_000  # 1 ms


def nonadjacent_dups(t: np.ndarray) -> list[tuple[int, int]]:
    """(earlier_idx, later_idx) pairs with |t_i - t_j| < NEAR_DUP_NS, j > i + 1."""
    order = np.argsort(t, kind="stable")
    ts = t[order]
    pairs = []
    for k in range(1, ts.size):
        m = k - 1
        while m >= 0 and ts[k] - ts[m] < NEAR_DUP_NS:
            i, j = sorted((int(order[m]), int(order[k])))
            if j > i + 1:
                pairs.append((i, j))
            m -= 1
    return sorted(pairs)


def oxts_line(data_dir: Path, idx: int) -> str | None:
    f = data_dir / f"{idx:010d}.txt"
    return f.read_text().strip() if f.exists() else None


def audit(path: Path, root: Path) -> dict:
    t = load_ts(path)
    dt = np.diff(t) / 1e9  # seconds
    pairs = nonadjacent_dups(t)
    same = diff = -1  # -1: value check not applicable
    data_dir = path.parent / "data"
    if path.parent.name == "oxts" and data_dir.is_dir():
        same = diff = 0
        for i, j in pairs:
            a, b = oxts_line(data_dir, i), oxts_line(data_dir, j)
            if a is not None and a == b:
                same += 1
            else:
                diff += 1
        for i, j in pairs:
            print(f"  [{path.parent.name}] non-adjacent dup idx {i} ~ {j} "
                  f"(dt {(t[j] - t[i]) / 1e6:+.3f} ms)")
    med = float(np.median(dt)) if dt.size else float("nan")
    return {
        "stream": str(path.relative_to(root)),
        "n": int(t.size),
        "t0": pd.Timestamp(t[0]).isoformat() if t.size else "",
        "t1": pd.Timestamp(t[-1]).isoformat() if t.size else "",
        "dur_s": (t[-1] - t[0]) / 1e9 if t.size > 1 else 0.0,
        "rate_hz": 1.0 / med if med > 0 else float("nan"),
        "dt_med_ms": med * 1e3,
        "dt_p01_ms": float(np.percentile(dt, 1)) * 1e3 if dt.size else np.nan,
        "dt_p99_ms": float(np.percentile(dt, 99)) * 1e3 if dt.size else np.nan,
        "jitter_std_ms": float(np.std(dt)) * 1e3 if dt.size else np.nan,
        "dup": int(np.sum(dt == 0)),
        "reverse": int(np.sum(dt < 0)),
        "nonadj_dup": len(pairs),  # pairs: k copies -> k(k-1)/2
        "nonadj_dup_rows": len({j for _, j in pairs}),  # rows to drop: k copies -> k-1
        "nonadj_dup_same": same,
        "nonadj_dup_diff": diff,
        "gaps": int(np.sum(dt > 1.5 * med)) if med > 0 else 0,
        "max_gap_ms": float(dt.max()) * 1e3 if dt.size else np.nan,
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1]).expanduser().resolve()
    files = sorted(root.rglob("timestamps*.txt"))
    if not files:
        sys.exit(f"no timestamps*.txt under {root}")

    df = pd.DataFrame([audit(f, root) for f in files])
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print(df.round(3).to_string(index=False))

    out = root / "ts_audit.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved: {out}")

    # Velodyne scan duration (unsynced only): end - start per scan
    vs, ve = root / "velodyne_points/timestamps_start.txt", root / "velodyne_points/timestamps_end.txt"
    if vs.exists() and ve.exists():
        s, e = load_ts(vs), load_ts(ve)
        n = min(s.size, e.size)
        d = (e[:n] - s[:n]) / 1e6
        print(f"\nvelodyne scan duration [ms]: median {np.median(d):.2f}, "
              f"min {d.min():.2f}, max {d.max():.2f}  (deskew 근사 기준)")


if __name__ == "__main__":
    main()
