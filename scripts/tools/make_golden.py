#!/usr/bin/env python3
"""Golden data for the C++ ESKF port (ros2/loc_eskf/test/test_golden.cpp).

Runs the Python reference (locpy.eskf.ESKF) on a synthetic noisy circle with a tilted
start, biases and a GNSS lever arm, and records every input event plus the expected
state and covariance after each update and every 50 predicts. Event mix: predict
(100 Hz), GNSS (1 Hz), NHC / ZUPT+ZARU (10 Hz). The events only exercise the code paths;
they are not meant to be physically consistent (ZUPT while moving etc.).

  python scripts/tools/make_golden.py [--out ros2/loc_eskf/test/golden/golden.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from locpy import eskf, so3, synth  # noqa: E402


def fmt(v):
    return ",".join(repr(float(x)) for x in np.ravel(v))


def state(x):
    return np.r_[x.p, x.v, x.q, x.ba, x.bg]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "ros2/loc_eskf/test/golden/golden.csv")
    ap.add_argument("--T", type=float, default=12.0)
    a = ap.parse_args()

    noise = eskf.NoiseParams(acc_n=0.05, gyr_n=3e-3, acc_w=1e-3, gyr_w=1e-4)
    lever = np.array([0.5, 0.2, -0.3])
    tr = synth.make_truth("circle", T=a.T)
    sd = synth.make_sensors(tr, noise, [0.05, -0.03, 0.04], [0.002, -0.001, 0.003],
                            gnss_sigma=1.5, lever_arm=lever, seed=11)
    x0 = synth.truth_state(sd, 0)
    x0 = eskf.inject(x0, np.r_[[0.5, -0.3, 0.2], [0.1, 0, -0.05], np.radians([1, -1.5, 4]),
                               [0.01, 0, 0], [0, 0.001, 0]])
    P0 = synth.default_P0()
    f = eskf.ESKF(x0, P0, noise, g=9.79, lever_arm=lever)
    lines = [f"init,{fmt(state(x0))},{fmt(P0)},{noise.acc_n!r},{noise.gyr_n!r},"
             f"{noise.acc_w!r},{noise.gyr_w!r},9.79,{fmt(lever)}"]

    def check(nis=0.0):
        lines.append(f"check,{fmt(state(f.x))},{fmt(f.P)},{nis!r}")

    gnss_at = {int(i): j for j, i in enumerate(sd.gnss_idx)}
    t = tr.t
    for i in range(1, len(t)):
        args = (sd.w_m[i - 1], sd.f_m[i - 1], sd.w_m[i], sd.f_m[i], float(t[i] - t[i - 1]))
        f.predict(*args)
        lines.append(f"predict,{fmt(np.r_[args[0], args[1], args[2], args[3]])},{args[4]!r}")
        if i % 50 == 0:
            check()
        if i in gnss_at:
            z = sd.gnss[gnss_at[i]]
            Rd = np.array([2.25, 2.25, 9.0])
            info = f.update_gnss(z, np.diag(Rd))
            lines.append(f"gnss,{fmt(z)},{fmt(Rd)}")
            check(info.nis)
        if i % 10 == 0:
            if t[i] < 4.0:
                info = f.update_zero_velocity(0.2)
                lines.append("zupt,0.2")
                check(info.nis)
                wm = sd.w_m[max(0, i - 100):i + 1].mean(0)
                info = f.update_zero_rate(wm, 5e-3)
                lines.append(f"zaru,{fmt(wm)},0.005")
                check(info.nis)
            else:
                info = f.update_nhc(0.2)
                lines.append("nhc,0.2")
                if i % 50 == 0:
                    check(info.nis)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({len(lines)} lines, {sum(l.startswith('check') for l in lines)} checks)")


if __name__ == "__main__":
    main()
