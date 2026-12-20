#!/usr/bin/env python3
"""Weeks 5-6 step 1: IMU dead reckoning on noise-free synthetic inputs.

Checks the nominal integrator (locpy.eskf.propagate_nominal) against analytic truth,
and shows how fast an uncompensated bias turns into position error. No ROS, no data.

  python scripts/tools/deadreckon_demo.py [--rate 100] [--g 9.79]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import eskf, so3  # noqa: E402


def const_inputs(T, rate, w_b, f_b):
    t = np.arange(0.0, T + 1e-9, 1.0 / rate)
    return t, np.tile(w_b, (len(t), 1)), np.tile(f_b, (len(t), 1))


def run(x0, t, w, f, g, scheme="midpoint"):
    return eskf.integrate_imu(x0, t, w, f, g, scheme)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--g", type=float, default=9.79)
    a = ap.parse_args()
    g, rate = a.g, a.rate
    up = np.array([0.0, 0.0, g])

    print(f"IMU {rate:.0f} Hz, g = {g}\n")

    # A. stationary, level
    t, w, f = const_inputs(100.0, rate, np.zeros(3), up)
    xs = run(eskf.NominalState(), t, w, f, g)
    print(f"[A] stationary 100 s          |p| = {np.linalg.norm(xs[-1].p):.3e} m")

    # B. circle: V = 10 m/s forward, yaw rate 0.1 rad/s (left), one lap
    V, Om = 10.0, 0.1
    T = 2 * np.pi / Om
    t, w, f = const_inputs(T, rate, np.array([0, 0, Om]), np.array([0, V * Om, g]))
    x0 = eskf.NominalState(v=np.array([V, 0.0, 0.0]))
    for scheme in ("midpoint", "euler"):
        xs = run(x0, t, w, f, g, scheme)
        tt = t[-1]
        p_true = np.array([V / Om * np.sin(Om * tt), V / Om * (1 - np.cos(Om * tt)), 0])
        yaw_err = np.degrees(so3.log(so3.exp([0, 0, Om * tt]).T @ xs[-1].R)[2])
        name = f"{scheme:<8s}"
        print(f"[B] circle 1 lap ({T:.1f} s) {name}  pos err = "
              f"{np.linalg.norm(xs[-1].p - p_true):.3e} m, yaw err = {yaw_err:.2e} deg")

    # C. accel bias 0.1 m/s^2 on body x, not compensated
    t, w, f = const_inputs(60.0, rate, np.zeros(3), up + [0.1, 0, 0])
    xs = run(eskf.NominalState(), t, w, f, g)
    print("[C] acc bias x 0.1 m/s^2      " + "  ".join(
        f"t={s:>2d}s: {np.linalg.norm(xs[int(s * rate)].p):7.2f} m" for s in (10, 30, 60)))

    # D. gyro bias 0.0017 rad/s on body x (MU1 measured size), not compensated
    t, w, f = const_inputs(60.0, rate, np.array([0.0017, 0, 0]), up)
    xs = run(eskf.NominalState(), t, w, f, g)
    print("[D] gyro bias x 0.0017 rad/s  " + "  ".join(
        f"t={s:>2d}s: {np.linalg.norm(xs[int(s * rate)].p):7.2f} m" for s in (10, 30, 60)))


if __name__ == "__main__":
    main()
