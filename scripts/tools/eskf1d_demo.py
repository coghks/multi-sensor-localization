#!/usr/bin/env python3
"""Weeks 5-6 step 2-1: the 1D ESKF from lecture session 3, run in code.

  [A] one predict step = slide 6 table          [B] inject/reset = slide 9 numbers
  [C] lecture figure e17 run (bias estimate)    [D] GNSS outage 60-90 s
  [E] stationary vs moving, with/without ZUPT: how fast the bias is found

  python scripts/tools/eskf1d_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import eskf1d  # noqa: E402

np.set_printoptions(precision=4, suppress=True)


def at(r, sec):
    return int(round(sec / (r["t"][1] - r["t"][0])))


def first_within(r, tol):
    """First time after which |b_hat - b| stays below tol."""
    err = np.abs(r["x"][:, 2] - r["ba"])
    bad = np.nonzero(err >= tol)[0]
    if len(bad) == 0:
        return 0.0
    return r["t"][bad[-1] + 1] if bad[-1] + 1 < len(r["t"]) else float("nan")


def main() -> None:
    print("[A] predict 1 step, dt = 1, P = diag(4, 1, 0.01), Q = 0")
    f = eskf1d.ESKF1D([0, 0, 0], np.diag([4.0, 1.0, 0.01]), sig_a=0.0, sig_bw=0.0)
    f.predict(a_m=0.0, dt=1.0)
    print(f.P, "\n")

    print("[B] inject: nominal [100, 10, 0] + dx [1.5, 0.2, 0.01]")
    print("   ->", eskf1d.inject([100, 10, 0], [1.5, 0.2, 0.01]), " (then dx reset to 0)\n")

    print("[C] sine motion, true bias 0.05, GNSS 1 Hz sigma 2 m, 120 s")
    r = eskf1d.simulate()
    for s in (1, 30, 120):
        i = at(r, s)
        print(f"   t={s:4d}s  b_hat = {r['x'][i, 2]:.3f} +- {r['sd'][i, 2]:.3f}   "
              f"pos err = {r['x'][i, 0] - r['p'][i]:+.2f} m (sigma {r['sd'][i, 0]:.2f})")
    print()

    print("[D] same run, GNSS outage 60-90 s")
    r = eskf1d.simulate(outage=(60, 90))
    for s in (60, 75, 89.99, 91):
        i = at(r, s)
        print(f"   t={s:6.2f}s  pos sigma = {r['sd'][i, 0]:6.2f} m   b_hat = {r['x'][i, 2]:.4f}")
    print()

    print("[E] time until |b_hat - 0.05| stays < 0.01")
    for label, kw in (("sine, GNSS only", dict(motion="sine")),
                      ("still, GNSS only", dict(motion="still")),
                      ("still, GNSS + ZUPT", dict(motion="still", zupt=True))):
        r = eskf1d.simulate(**kw)
        print(f"   {label:18s}: {first_within(r, 0.01):6.1f} s   "
              f"end b_hat = {r['x'][-1, 2]:.4f} +- {r['sd'][-1, 2]:.4f}")


if __name__ == "__main__":
    main()
