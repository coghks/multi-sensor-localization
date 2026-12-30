#!/usr/bin/env python3
"""Compare trajectory CSVs (t_host, e, n, u, [ve, vn, vu,] yaw_deg) with each other and
with ground truth.

  python scripts/tools/traj_compare.py BAG CONFIG ref.csv other.csv [...] [--window A B]

ref.csv is the reference (e.g. eskf_offline.py --csv): every other file is compared with
it at common time stamps (B1 node vs Python should agree to ~1e-6 m if nothing was late).
Then each file vs ground truth (horizontal / vertical / yaw), like eskf_offline.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from locpy import offline  # noqa: E402
from locpy.frames import FrameGraph  # noqa: E402


def stats(x):
    x = np.abs(np.asarray(x))
    return f"median {np.median(x):7.3f}  p90 {np.percentile(x, 90):7.3f}  max {x.max():7.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--window", type=float, nargs=2, help="s after the first GT epoch")
    ap.add_argument("--plot", type=Path, help="top view and errors against ground truth")
    a = ap.parse_args()

    cfg = yaml.safe_load(a.config.read_text())
    R_sb = FrameGraph.from_config(cfg).lookup("span_link", "base_link")[:3, :3]
    gt = pd.read_csv(a.bag.expanduser() / "ground_truth.csv")
    gt_t, gt_p, _, gt_R = offline.gt_to_base(gt, R_sb)
    tr = [pd.read_csv(p) for p in a.csv]

    for d in tr:   # writers print stamps with different digits: match on the microsecond
        d["t_key"] = np.round(d["t_host"].to_numpy() * 1e6).astype(np.int64)
    ref = tr[0]
    for p, d in zip(a.csv[1:], tr[1:]):
        m = pd.merge(ref, d, on="t_key", suffixes=("_a", "_b"))
        dp = np.linalg.norm(m[["e_a", "n_a", "u_a"]].to_numpy() - m[["e_b", "n_b", "u_b"]].to_numpy(), axis=1)
        dy = np.degrees(offline.wrap(np.radians(m["yaw_deg_a"] - m["yaw_deg_b"])))
        print(f"{p.name} vs {a.csv[0].name}: {len(m)} common stamps (of {len(ref)} / {len(d)})")
        if len(m) < 0.5 * min(len(ref), len(d)):
            print("  (different filter clocks: compared with GT only)")
            continue
        print(f"  |dp| max {dp.max():.2e} m, |dyaw| max {np.abs(dy).max():.2e} deg, "
              f"p90 |dp| {np.percentile(dp, 90):.2e} m")
        t_rel = m["t_host_a"].to_numpy() - gt_t[0]
        for thr in (1e-4, 1e-2, 1.0):
            k = np.flatnonzero(dp > thr)
            if len(k):
                print(f"  first |dp| > {thr:g} m at t = {t_rel[k[0]]:.1f} s (since first GT)")
        print(f"  first / last stamp: {t_rel[0]:.2f} / {t_rel[-1]:.2f} s; "
              f"ref {ref['t_host'].iloc[0] - gt_t[0]:.2f} / {ref['t_host'].iloc[-1] - gt_t[0]:.2f}, "
              f"this {d['t_host'].iloc[0] - gt_t[0]:.2f} / {d['t_host'].iloc[-1] - gt_t[0]:.2f}")
    print()
    curves = []
    for p, d in zip(a.csv, tr):
        t = d["t_host"].to_numpy()
        keep = (t >= gt_t[0]) & (t <= gt_t[-1])
        if a.window:
            keep &= (t >= gt_t[0] + a.window[0]) & (t <= gt_t[0] + a.window[1])
        t = t[keep]
        g = offline.interp_rows(t, gt_t, gt_p)
        e = d[["e", "n", "u"]].to_numpy()[keep] - g
        inp = offline.Inputs(imu_t=t, w=None, f=None, gnss_t=None, gnss_p=None, gnss_cov=None,
                             gt_t=gt_t, gt_p=gt_p, gt_v=gt_p, gt_R=gt_R)
        gy = np.array([offline.yaw_of(offline.gt_state_at(inp, ti).R) for ti in t])  # slerp
        dy = np.degrees(offline.wrap(np.radians(d["yaw_deg"].to_numpy()[keep]) - gy))
        print(f"{p.name} vs GT ({len(t)} samples)")
        print(f"  horizontal [m] {stats(np.hypot(e[:, 0], e[:, 1]))}")
        print(f"  vertical   [m] {stats(e[:, 2])}")
        print(f"  yaw      [deg] {stats(dy)}")
        curves.append((p.stem, t - gt_t[0], g + e, e, dy))
    if a.plot:
        plot(a.plot, gt_p, curves)
        print("wrote", a.plot)


def plot(path, gt_p, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = plt.figure(figsize=(15, 8))
    ax = f.add_subplot(1, 2, 1)
    ax.plot(gt_p[:, 0], gt_p[:, 1], "k-", lw=2.5, label="ground truth")
    b = [f.add_subplot(3, 2, 2)]
    b += [f.add_subplot(3, 2, k, sharex=b[0]) for k in (4, 6)]
    for i, (name, t, p, e, dy) in enumerate(curves):
        st = dict(color=f"C{i}", ls="-" if i == 0 else "--", lw=1.8 if i == 0 else 1.2)
        ax.plot(p[:, 0], p[:, 1], label=name, **st)
        for x, y in zip(b, (np.hypot(e[:, 0], e[:, 1]), e[:, 2], dy)):
            x.plot(t, y, label=name, **st)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("east [m]"); ax.set_ylabel("north [m]"); ax.legend()
    for x, n in zip(b, ("horizontal error [m]", "vertical error [m]", "yaw error [deg]")):
        x.set_ylabel(n); x.grid(alpha=0.3)
    b[0].legend(); b[2].set_xlabel("t since first ground truth [s]")
    f.tight_layout()
    f.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
