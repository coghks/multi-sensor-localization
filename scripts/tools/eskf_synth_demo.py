#!/usr/bin/env python3
"""Weeks 5-6 steps 2-3: 15-state ESKF on synthetic stationary / straight / circle data.

IMU 100 Hz, GNSS 1 Hz (sigma 1 m), 120 s. True biases ba = (0.05, -0.03, 0.04) m/s^2,
bg = (0.002, -0.001, 0.003) rad/s. Initial sigmas: yaw 10 deg, roll/pitch 2 deg,
ba 0.05, bg 0.005. Prints what is found (sigma shrinks) and what is not, plus
consistency (NEES ~ 15, NIS ~ 3 when the filter's P is honest).

  python scripts/tools/eskf_synth_demo.py [--T 120] [--plot out.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import eskf, synth  # noqa: E402

NOISE = eskf.NoiseParams()
BA0, BG0 = [0.05, -0.03, 0.04], [0.002, -0.001, 0.003]
D = 180 / np.pi


def one(kind, T, seed=1, outage=None, lever_true=(0, 0, 0), lever_filter=(0, 0, 0)):
    tr = synth.make_truth(kind, T=T)
    sd = synth.make_sensors(tr, NOISE, BA0, BG0, seed=seed, outage=outage,
                            lever_arm=lever_true)
    return synth.run_filter(sd, synth.default_P0(), NOISE, seed=1000 + seed,
                            lever_arm=lever_filter)


def row(name, r):
    s, e = r["sig"][-1], r["err"][-1]
    inside = (np.abs(r["err"]) < 3 * r["sig"]).mean() * 100
    print(f"  {name:22s} {s[8]*D:6.2f}  {s[9]:.4f} {s[10]:.4f} {s[11]:.4f}  {s[14]:.5f}"
          f"  {np.linalg.norm(e[0:3]):5.2f}  {r['nees'][100:].mean():5.1f} "
          f"{r['nis'].mean():6.2f}  {inside:5.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=120.0)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()
    T = a.T

    print(f"end-of-run 1-sigma (start: yaw 10 deg, ba 0.05, bg 0.005), T = {T:.0f} s\n")
    print(f"  {'scenario':22s} {'yaw°':>6s}  {'ba_x':6s} {'ba_y':6s} {'ba_z':6s}  "
          f"{'bg_z':7s}  {'|dp|':>5s}  {'NEES':>5s} {'NIS':>6s}  in3σ")
    runs = {}
    for kind in ("still", "straight", "circle"):
        runs[kind] = one(kind, T)
        row(kind, runs[kind])
    print()
    r = one("straight", T, outage=(60, 90))
    i60, i90 = int(60 * 100), int(90 * 100) - 1
    print(f"  straight, GNSS outage 60-90 s: pos sigma {r['sig'][i60, 0]:.2f} -> "
          f"{r['sig'][i90, 0]:.2f} m, pos error at 90 s {np.linalg.norm(r['err'][i90, :3]):.2f} m")
    row("straight + outage", r)
    print()
    row("circle, lever modelled", one("circle", T, lever_true=(1.5, 0, 0),
                                      lever_filter=(1.5, 0, 0)))
    row("circle, lever ignored", one("circle", T, lever_true=(1.5, 0, 0)))

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f, axs = plt.subplots(3, 3, figsize=(14, 8), sharex=True)
        for c, (kind, r) in enumerate(runs.items()):
            t = r["t"]
            for k, (j, lab, sc) in enumerate([(0, "pos x err (m)", 1), (8, "yaw err (deg)", D),
                                              (11, "ba_z err (m/s²)", 1)]):
                ax = axs[k, c]
                ax.fill_between(t, -3 * r["sig"][:, j] * sc, 3 * r["sig"][:, j] * sc,
                                alpha=0.2, lw=0, label="±3σ")
                ax.plot(t, r["err"][:, j] * sc, lw=1, label="error")
                ax.set_ylabel(lab)
                if k == 0:
                    ax.set_title(kind)
            axs[-1, c].set_xlabel("t (s)")
        axs[0, 0].legend(loc="upper right")
        f.tight_layout()
        f.savefig(a.plot, dpi=110)
        print("\nwrote", a.plot)


if __name__ == "__main__":
    main()
