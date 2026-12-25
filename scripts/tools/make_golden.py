#!/usr/bin/env python3
"""Golden data for the C++ ESKF port (ros2/loc_eskf/test/).

golden.csv (test_golden.cpp): the bare filter.

Runs the Python reference (locpy.eskf.ESKF) on a synthetic noisy circle with a tilted
start, biases and a GNSS lever arm, and records every input event plus the expected
state and covariance after each update and every 50 predicts. Event mix: predict
(100 Hz), GNSS (1 Hz), NHC / ZUPT+ZARU (10 Hz). The events only exercise the code paths;
they are not meant to be physically consistent (ZUPT while moving etc.).

localizer.csv (test_localizer.cpp): the whole pipeline, offline.run on a synthetic
drive (parked with GNSS jumps -> turn), with static init, ZUPT/ZARU, NHC, gate +
re-acquisition, a GNSS outlier, an IMU gap and fixes between IMU samples.

  python scripts/tools/make_golden.py [--out-dir ros2/loc_eskf/test/golden]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from locpy import eskf, offline, so3, synth  # noqa: E402


def fmt(v):
    return ",".join(repr(float(x)) for x in np.ravel(v))


def state(x):
    return np.r_[x.p, x.v, x.q, x.ba, x.bg]


def filter_golden(out: Path, T: float = 12.0) -> None:
    class a:  # noqa: N801
        pass
    a.T, a.out = T, out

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
    a.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({len(lines)} lines, {sum(l.startswith('check') for l in lines)} checks)")


def parked_then_turn(T, t_go, V=6.0, r=25.0, rate=100.0, g=9.79):
    t = np.arange(0.0, T + 1e-9, 1.0 / rate)
    x = np.clip((t - t_go) / 5.0, 0, 1)
    Vt = V * 0.5 * (1 - np.cos(np.pi * x))
    dV = np.where((x > 0) & (x < 1), V * 0.5 * np.pi / 5.0 * np.sin(np.pi * x), 0.0)
    om = Vt / r
    dt = 1.0 / rate
    psi = 0.7 + np.r_[0, np.cumsum(0.5 * (om[1:] + om[:-1]) * dt)]
    c, s_ = np.cos(psi), np.sin(psi)
    v = np.stack([Vt * c, Vt * s_, 0 * t], 1)
    a = np.stack([dV * c - Vt * om * s_, dV * s_ + Vt * om * c, 0 * t], 1)
    p = np.r_[[np.zeros(3)], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt, 0)]
    R = np.array([synth._rz(ps) for ps in psi])
    w = np.stack([0 * t, 0 * t, om], 1)
    f = np.einsum("nji,nj->ni", R, a - [0, 0, -g])
    return synth.Truth(t, p, v, R, w, f)


LOC_OPTIONS = dict(static_init=5.0, sigma_h_min=1.5, sigma_v_min=3.0, max_reject=2,
                   nhc_sigma=0.2, nhc_min_speed=0.5, zupt_sigma=0.05, zaru_sigma=5e-3,
                   static_gyro_thr=0.01, static_acc_std_thr=0.3)


def localizer_golden(out: Path, T: float = 45.0) -> None:
    noise = eskf.NoiseParams()
    lever = np.array([0.4, -0.1, 1.1])
    tr = parked_then_turn(T, t_go=15.0)
    sd = synth.make_sensors(tr, noise, [0.03, -0.02, 0.05], [0.001, -0.002, 0.003],
                            gnss_sigma=1.5, lever_arm=lever, seed=7)
    rng = np.random.default_rng(3)
    gnss_t = tr.t[sd.gnss_idx] + 0.0033            # fixes between IMU samples
    gnss = sd.gnss.copy()
    jump = gnss_t < 12
    gnss[jump] += rng.normal(0, 20, (jump.sum(), 3)) * [1, 1, 0]   # urban start
    gnss[np.argmin(np.abs(gnss_t - 35.0))] += [40.0, -25.0, 0]      # one outlier
    keep = ~((tr.t > 28.0) & (tr.t < 28.7))                          # IMU gap 0.7 s
    t0 = 1e5                                                          # host-clock like offset
    gi = np.arange(0, len(tr.t), 10)
    inp = offline.Inputs(imu_t=tr.t[keep] + t0, w=sd.w_m[keep], f=sd.f_m[keep],
                         gnss_t=gnss_t + t0, gnss_p=gnss,
                         gnss_cov=np.tile([1.0, 1.0, 4.0], (len(gnss_t), 1)),
                         gt_t=tr.t[gi] + t0, gt_p=tr.p[gi], gt_v=tr.v[gi], gt_R=tr.R[gi],
                         lever=lever, g=9.79)
    o = offline.Options(noise=noise, **LOC_OPTIONS)
    r = offline.run(inp, o)
    x0 = offline.gt_state_at(inp, r["t0"])
    n = max(2, int(round(1.0 / np.median(np.diff(inp.imu_t)))))
    cfg = dict(lag=0.25, gate=o.gate, acc_n=noise.acc_n, gyr_n=noise.gyr_n, acc_w=noise.acc_w,
               gyr_w=noise.gyr_w, zupt_max_speed=o.zupt_max_speed, nhc_hz=o.nhc_hz,
               log_hz=o.log_hz, static_window=n, gravity=inp.g, **LOC_OPTIONS)
    lines = ["cfg," + ",".join(f"{k}={float(v)!r}" for k, v in cfg.items()),
             f"lever,{fmt(lever)}",
             f"P0,{fmt(o.P0_sigma)}",
             f"init,{float(r['t0'])!r},{fmt(state(x0))}"]
    lines += [f"imu,{float(t)!r},{fmt(w)},{fmt(f)}" for t, w, f in zip(inp.imu_t, inp.w, inp.f)]
    lines += [f"gnss,{float(t)!r},{fmt(p)},{fmt(c)}" for t, p, c in
              zip(inp.gnss_t, inp.gnss_p, inp.gnss_cov)]
    for k in range(len(r["t"])):
        lines.append(f"log,{float(r['t'][k])!r},{fmt(r['p'][k])},{fmt(r['v'][k])},{fmt(r['R'][k])},"
                     f"{fmt(r['sig'][k])},{fmt(r['ba'][k])},{fmt(r['bg'][k])}")
    for t, nis, u in zip(r["gnss_t"], r["gnss_nis"], r["gnss_used"]):
        lines.append(f"gres,{float(t)!r},{float(nis)!r},{int(u)}")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(r['t'])} log rows, {int(r['gnss_used'].sum())}/"
          f"{len(r['gnss_used'])} fixes used, {r['n_reacquire']} re-acquisitions, "
          f"{int(r['static'].sum())} still samples)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "ros2/loc_eskf/test/golden")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    filter_golden(a.out_dir / "golden.csv")
    localizer_golden(a.out_dir / "localizer.csv")


if __name__ == "__main__":
    main()
