#!/usr/bin/env python3
"""KITTI Raw timestamp audit (G0).

Usage:
    python kitti_ts_audit.py ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_extract
    python kitti_ts_audit.py ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync

Walks every */timestamps*.txt under the drive dir and prints per-sensor stats:
count, time range, mean rate, dt percentiles, jitter, duplicates, reversals,
and gaps (dt > 1.5 x median).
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


def audit(path: Path, root: Path) -> dict:
    t = load_ts(path)
    dt = np.diff(t) / 1e9  # seconds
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
