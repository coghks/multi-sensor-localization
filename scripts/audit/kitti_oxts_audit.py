#!/usr/bin/env python3
"""KITTI OXTS IMU audit (G0): is gravity included in ax/ay/az?

Usage:
    python kitti_oxts_audit.py ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_extract

Checks (devkit field order: lat lon alt roll pitch yaw vn ve vf vl vu
ax ay az af al au wx wy wz wf wl wu ...; body frame x=fwd, y=left, z=up):

1. Static segments (|v| < V_STATIC and |w| < W_STATIC): mean a and |a|.
   Specific force at rest = -gravity = +g on the up axis. |a| ~ 9.81 -> included.
2. Whole-drive mean of az / au. Vertical motion averages to ~0 over a drive,
   so mean ~ +9.8 -> included, ~ 0 -> removed.
3. Longitudinal consistency: ax vs d(vf)/dt. If gravity is included,
   ax - dvf/dt ~ -g*sin(pitch) (fit slope ~ -g); if removed, residual ~ 0.
   This also pins down the pitch sign convention.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.80665
V_STATIC = 0.05   # m/s
W_STATIC = 0.01   # rad/s
COLS = ["lat", "lon", "alt", "roll", "pitch", "yaw", "vn", "ve", "vf", "vl", "vu",
        "ax", "ay", "az", "af", "al", "au", "wx", "wy", "wz", "wf", "wl", "wu"]


def load(root: Path) -> pd.DataFrame:
    d = root / "oxts"
    rows = [np.fromstring(f.read_text(), sep=" ")[: len(COLS)]
            for f in sorted((d / "data").glob("*.txt"))]
    df = pd.DataFrame(rows, columns=COLS)
    lines = [l.strip() for l in (d / "timestamps.txt").read_text().splitlines() if l.strip()]
    df["t"] = pd.to_datetime(lines, format="%Y-%m-%d %H:%M:%S.%f").asi8 / 1e9
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Offline policy (report 2.2): stable sort, drop |dt|<1ms identical rows."""
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    dup = (df["t"].diff().abs() < 1e-3) & (df[COLS].diff().abs().max(axis=1) == 0)
    return df[~dup].reset_index(drop=True)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1]).expanduser().resolve()
    df = clean(load(root))
    t = df["t"].to_numpy()
    print(f"oxts samples (cleaned): {len(df)}, span {t[-1] - t[0]:.2f} s")

    spd = np.hypot(df["vf"], df["vl"])
    print(f"speed [m/s]: min {spd.min():.3f}, median {spd.median():.3f}, max {spd.max():.3f}")

    # 1. static
    wn = np.linalg.norm(df[["wx", "wy", "wz"]].to_numpy(), axis=1)
    static = (spd < V_STATIC) & (wn < W_STATIC)
    print(f"\n[1] static samples: {int(static.sum())}")
    if static.sum() > 0:
        a = df.loc[static, ["ax", "ay", "az"]]
        print(f"    mean a = {a.mean().round(3).to_dict()}, "
              f"|a| = {np.linalg.norm(a.mean()):.3f}")
    else:
        print("    none (vehicle never stops) -> rely on [2], [3]")

    # 2. whole-drive mean
    print("\n[2] whole-drive mean [m/s^2]")
    for c in ["ax", "ay", "az", "af", "al", "au"]:
        print(f"    {c}: mean {df[c].mean():+.3f}, std {df[c].std():.3f}")
    na = np.linalg.norm(df[["ax", "ay", "az"]].to_numpy(), axis=1)
    print(f"    |a| (body): median {np.median(na):.3f}")

    # 3. longitudinal: ax - dvf/dt vs sin(pitch)
    dvf = np.gradient(df["vf"].to_numpy(), t)
    # smooth both sides equally (10-sample moving avg, ~0.1 s) to tame diff noise
    k = np.ones(10) / 10
    res = np.convolve(df["ax"].to_numpy() - dvf, k, mode="same")
    sp = np.convolve(np.sin(df["pitch"].to_numpy()), k, mode="same")
    sl = slice(10, -10)
    A = np.vstack([sp[sl], np.ones_like(sp[sl])]).T
    (slope, icpt), *_ = np.linalg.lstsq(A, res[sl], rcond=None)
    r = np.corrcoef(sp[sl], res[sl])[0, 1]
    print(f"\n[3] ax - dvf/dt = slope*sin(pitch) + c")
    print(f"    slope {slope:+.3f} (gravity incl. -> ~ -{G:.2f} with pitch>0 nose-down;"
          f" ~ +{G:.2f} with pitch>0 nose-up), c {icpt:+.3f}, r {r:+.3f}")
    print(f"    pitch range [deg]: {np.degrees(df['pitch'].min()):+.2f} ~ "
          f"{np.degrees(df['pitch'].max()):+.2f}")
    print(f"    residual std {np.std(res[sl]):.3f}, ax-dvf/dt mean {np.mean(res[sl]):+.3f}")


if __name__ == "__main__":
    main()
