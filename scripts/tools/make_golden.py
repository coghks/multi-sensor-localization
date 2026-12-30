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

golden_clone.csv, localizer_lidar.csv: the same two with LiDAR odometry (weeks 9-12): cloned
pose, relative-pose updates, NHC direction; and offline.run with GNSS sigma scale, the B4 fault
handling and one of every fault it handles.

lidar_scans.f32 + lidar_odom.csv (test_lidar_odometry.cpp): coarse scans of a synthetic street
(float32 x y z in firing order, no time field, like 20190428) and what locpy.lidar.odometry
makes of them; one scan is garbage.

  python scripts/tools/make_golden.py [--out-dir ros2/loc_eskf/test/golden]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from locpy import eskf, faults, offline, so3, synth  # noqa: E402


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


def filter_clone_golden(out: Path, T: float = 6.0) -> None:
    noise = eskf.NoiseParams(acc_n=0.05, gyr_n=3e-3, acc_w=1e-3, gyr_w=1e-4)
    lever = np.array([0.5, 0.2, -0.3])
    tr = synth.make_truth("circle", T=T)
    sd = synth.make_sensors(tr, noise, [0.05, -0.03, 0.04], [0.002, -0.001, 0.003],
                            gnss_sigma=1.5, lever_arm=lever, seed=12)
    x0 = eskf.inject(synth.truth_state(sd, 0), np.r_[[0.5, -0.3, 0.2], [0.1, 0, -0.05],
                                                     np.radians([1, -1.5, 4]), np.zeros(6)])
    P0 = synth.default_P0()
    f = eskf.ESKF(x0, P0, noise, g=9.79, lever_arm=lever)
    lines = [f"init,{fmt(state(x0))},{fmt(P0)},{noise.acc_n!r},{noise.gyr_n!r},"
             f"{noise.acc_w!r},{noise.gyr_w!r},9.79,{fmt(lever)}"]

    def check(nis=0.0):
        lines.append(f"check,{fmt(state(f.x))},{fmt(f.P)},{nis!r}")
        if f.clone is not None:
            lines.append(f"ccheck,{fmt(f.clone[0])},{fmt(f.clone[1])},{fmt(f.Pxc)},{fmt(f.Pcc)}")

    rng = np.random.default_rng(1)
    gnss_at = {int(i): j for j, i in enumerate(sd.gnss_idx)}
    sig = np.r_[0.02, 0.03, 0.05, np.radians([0.05, 0.06, 0.07])]
    kc, t = None, tr.t
    for i in range(1, len(t)):
        a = np.r_[sd.w_m[i - 1], sd.f_m[i - 1], sd.w_m[i], sd.f_m[i]]
        dt = float(t[i] - t[i - 1])
        f.predict(a[:3], a[3:6], a[6:9], a[9:], dt)
        lines.append(f"predict,{fmt(a)},{dt!r}")
        if i in gnss_at:
            z, Rd = sd.gnss[gnss_at[i]], np.array([2.25, 2.25, 9.0])
            info = f.update_gnss(z, np.diag(Rd))
            lines.append(f"gnss,{fmt(z)},{fmt(Rd)}")
            check(info.nis)
        if i % 25 == 10:
            info = f.update_nhc(0.2, -0.03)
            lines.append("nhc,0.2,-0.03")
            check(info.nis)
        if i == 330:
            var = [100.0, 64.0, 4.0]
            f.inflate_position(var)
            lines.append(f"inflate,{fmt(var)}")
            check()
        if i % 70 == 30:
            if kc is not None:
                n = rng.normal(0, 1, 6) * sig
                dp = tr.R[kc].T @ (tr.p[i] - tr.p[kc]) + n[:3]
                dR = tr.R[kc].T @ tr.R[i] @ so3.exp(n[3:])
                Rm = np.diag(sig ** 2)
                Rm[:3, :3] += 0.01 * np.outer([1, 2, 0], [1, 2, 0])
                info = f.update_relative_pose(dp, dR, Rm)
                lines.append(f"rel,{fmt(dp)},{fmt(dR)},{fmt(Rm)}")
                check(info.nis)
            f.clone_pose()
            kc = i
            lines.append("clone")
            check()
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines)} lines, {sum(l.startswith('check') for l in lines)} checks)")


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
    write_run(out, inp, o, LOC_OPTIONS)


def write_run(out: Path, inp, o, extra: dict, lo=None) -> dict:
    noise = o.noise
    r = offline.run(inp, o, lo)
    x0 = offline.gt_state_at(inp, r["t0"])
    n = max(2, int(round(1.0 / np.median(np.diff(inp.imu_t)))))
    cfg = dict(lag=0.25, gate=o.gate, acc_n=noise.acc_n, gyr_n=noise.gyr_n, acc_w=noise.acc_w,
               gyr_w=noise.gyr_w, zupt_max_speed=o.zupt_max_speed, nhc_hz=o.nhc_hz,
               log_hz=o.log_hz, static_window=n, gravity=inp.g, **extra)
    lines = ["cfg," + ",".join(f"{k}={float(v)!r}" for k, v in cfg.items()),
             f"lever,{fmt(inp.lever)}",
             f"P0,{fmt(o.P0_sigma)}",
             f"init,{float(r['t0'])!r},{fmt(state(x0))}"]
    lines += [f"imu,{float(t)!r},{fmt(w)},{fmt(f)}" for t, w, f in zip(inp.imu_t, inp.w, inp.f)]
    lines += [f"gnss,{float(t)!r},{fmt(p)},{fmt(c)}" for t, p, c in
              zip(inp.gnss_t, inp.gnss_p, inp.gnss_cov)]
    if lo is not None:
        lines += [f"lidar,{float(lo.t[i])!r},{fmt(lo.p[i])},{fmt(lo.R[i])},{int(lo.ok[i])},"
                  f"{float(lo.ratio[i])!r}" for i in range(len(lo.t))]
    for k in range(len(r["t"])):
        lines.append(f"log,{float(r['t'][k])!r},{fmt(r['p'][k])},{fmt(r['v'][k])},{fmt(r['R'][k])},"
                     f"{fmt(r['sig'][k])},{fmt(r['ba'][k])},{fmt(r['bg'][k])}"
                     + (f",{int(r['mode'][k])}" if lo is not None else ""))
    for t, nis, u in zip(r["gnss_t"], r["gnss_nis"], r["gnss_used"]):
        lines.append(f"gres,{float(t)!r},{float(nis)!r},{int(u)}")
    for t, nis, u, w in zip(r["lo_t"], r["lo_nis"], r["lo_used"], r["lo_weak"]):
        lines.append(f"lres,{float(t)!r},{float(nis)!r},{int(u)},{int(w)}")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(r['t'])} log rows, {int(r['gnss_used'].sum())}/"
          f"{len(r['gnss_used'])} fixes used, {r['n_reacquire']} re-acquisitions, "
          f"{int(r['static'].sum())} still samples)")
    return r


LIDAR_OPTIONS = dict(sigma_h_min=1.5, sigma_v_min=3.0, max_reject=3, gnss_scale=5.0,
                     nhc_sigma=0.2, nhc_yaw=-0.026, nhc_min_speed=0.5, zupt_sigma=0.05,
                     static_acc_std_thr=0.3, lo_interval=1.0, lo_sigma_p=0.03, lo_sigma_p_rel=0.004,
                     lo_sigma_th=0.06, lo_sigma_degenerate=8.0, **{**faults.B4, "max_reject_lo": 6})


def lidar_faults(T: float = 100.0, rate: float = 50.0):
    """Drive with LiDAR odometry and one of each fault -> Inputs, LidarOdom."""
    lever = np.array([0.4, -0.1, 1.1])
    tr = parked_then_turn(T, t_go=5.0, r=40.0, rate=rate)
    sd = synth.make_sensors(tr, eskf.NoiseParams(), [0.03, -0.02, 0.05], [0.001, -0.002, 0.003],
                            gnss_sigma=1.0, lever_arm=lever, seed=8)
    t0, gi = 1e5, np.arange(0, len(tr.t), 5)
    keep = ~((tr.t > 91.0) & (tr.t < 91.7))                          # IMU gap 0.7 s
    gnss_t = tr.t[sd.gnss_idx] + 0.0033
    inp = offline.Inputs(imu_t=tr.t[keep] + t0, w=sd.w_m[keep], f=sd.f_m[keep], gnss_t=gnss_t + t0,
                         gnss_p=sd.gnss, gnss_cov=np.tile([1.0, 1.0, 4.0], (len(gnss_t), 1)),
                         gt_t=tr.t[gi] + t0, gt_p=tr.p[gi], gt_v=tr.v[gi], gt_R=tr.R[gi],
                         lever=lever, g=9.79)
    rng = np.random.default_rng(5)                                   # 10 Hz, own world frame
    p, R = [np.zeros(3)], [offline.rot_z(1.0)]
    for a, b in zip(gi[:-1], gi[1:]):
        dp = tr.R[a].T @ (tr.p[b] - tr.p[a]) + rng.normal(0, 0.006, 3)
        if abs(tr.t[b] - 72.05) < 0.06:
            dp[0] += 4.0                                             # wrong and not reported
        p.append(p[-1] + R[-1] @ dp)
        R.append(R[-1] @ tr.R[a].T @ tr.R[b] @ so3.exp(rng.normal(0, 3e-4, 3)))
    ok = np.ones(len(gi), bool)
    ok[(tr.t[gi] > 84.25) & (tr.t[gi] < 84.45)] = False              # ICP failed
    lo = offline.LidarOdom(tr.t[gi] + 0.0071 + t0, np.array(p), np.array(R), ok,
                           rng.uniform(0.05, 0.5, len(gi)))
    lo = faults.lidar_drop(faults.lidar_slip(lo, t0, 52, 60), t0, 64, 69)
    inp = faults.gnss_drop(inp, 48, 68)
    inp = faults.gnss_offset(inp, 22, 38, offset=(15.0, -12.0, 0.0))  # jump gate
    return faults.gnss_offset(inp, 75, 84, offset=(80.0, -60.0, 0.0)), lo   # NIS gate, re-acquisition


def localizer_lidar_golden(out: Path) -> None:
    inp, lo = lidar_faults()
    r = write_run(out, inp, offline.Options(**LIDAR_OPTIONS), {**LIDAR_OPTIONS, "static_init": 0.0,
                  "static_gyro_thr": 0.01, "zaru_sigma": 5e-3, "lo_gate": offline.CHI2_6_999}, lo)
    e = np.hypot(*(r["p"] - offline.interp_rows(r["t"], inp.gt_t, inp.gt_p))[:, :2].T)
    print(f"  LiDAR {int(r['lo_used'].sum())}/{len(r['lo_used'])} used, {int(r['lo_weak'].sum())} weak, "
          f"{r['n_jump']} jump rejections, modes {np.bincount(r['mode'], minlength=4)}, "
          f"horizontal error max {e.max():.1f} end {e[-1]:.1f} m")


def lidar_drive(n: int, az_step: float, v: float = 9.0, period: float = 0.1):
    """n scans of a car on a street, turning and nodding a little -> [(t_end, xyz float32)], gyro t, w,
    R_bs, t_bs, start state (R, p, v_b)."""
    from locpy.lidar import synth as ls
    scene = ls.street(length=60.0 + v * period * n, seed=2)
    R_bs, t_bs = offline.rot_z(-np.pi / 2 + 0.02), np.array([0.1, 0.05, 0.3])
    ang = lambda t: np.array([0.01 * np.sin(3 * t), 0.012 * np.sin(4 * t), 0.15 * np.sin(1.2 * t)])  # noqa: E731
    Rt = lambda t: ls.rpy(*ang(t))                                                                   # noqa: E731
    gt = np.arange(-0.1, n * period + 0.1, 0.005)
    h = 1e-4
    gw = np.array([so3.log(Rt(t - h).T @ Rt(t + h)) / (2 * h) for t in gt])
    vel = np.array([Rt(t) @ [v, 0, 0] for t in gt]) * [1, 1, 0]
    pos = np.vstack([np.zeros(3), np.cumsum(0.5 * (vel[1:] + vel[:-1]) * 0.005, 0)]) + [0, 0, 1.7]
    p_at = lambda t: offline.interp_rows(t, gt, pos)                                                 # noqa: E731

    def pose(t):
        return Rt(t) @ R_bs, p_at(t) + Rt(t) @ t_bs
    out = []
    for k in range(n):
        s = ls.scan(scene, pose, t0=k * period, az0=1.0 - 0.01 * k, az_step_deg=az_step, seed=k)
        out.append((float(s.t.max()), s.xyz.astype(np.float32)))
    t0 = out[0][0]
    return out, gt, gw, R_bs, t_bs, (Rt(t0), p_at(t0), np.array([v, 0.0, 0.0]))


def lidar_golden(out_dir: Path, n: int = 14) -> None:
    from locpy.lidar import cloud, odometry, timing
    scans, gt, gw, R_bs, t_bs, (R0, p0, v0) = lidar_drive(n, az_step=2.0)
    rng = np.random.default_rng(0)                                   # garbage: ICP must fall back
    scans[9] = (scans[9][0], (rng.uniform(-3, 3, (300, 3)) + [0, 0, 30]).astype(np.float32))
    T_bs = np.eye(4)
    T_bs[:3, :3], T_bs[:3, 3] = R_bs, t_bs
    rate, elev = float(np.radians(-3603.0)), 0.31
    lines = [f"cfg,{rate!r},{elev!r},{fmt(R_bs)},{fmt(t_bs)}", f"init,{fmt(R0)},{fmt(p0)},{fmt(v0)}"]
    lines += [f"gyro,{float(t)!r},{fmt(w)}" for t, w in zip(gt, gw)]
    lo = odometry.LidarOdometry(odometry.OdomOptions(), R0, p0, v0)
    for t_end, x in scans:
        xyz = x.astype(float)
        rel = timing.times_from_order(xyz, rate)
        pts, keep = cloud.crop(cloud.correct_elevation(xyz, elev), T_bs)
        t = (t_end + rel - rel[-1])[keep]
        s = lo.step(pts, t, gt, gw)
        eig = s.res.info_t_eig if s.res else np.zeros(3)
        extra = [s.res.n_inlier, s.res.iterations, s.res.sigma2] if s.res else [0, 0, 0.0]
        lines.append(f"scan,{t_end!r},{len(x)},{float(s.t)!r},{fmt(s.R)},{fmt(s.p)},{int(s.fallback)},"
                     f"{int(s.keyframe)},{fmt(eig)},{fmt(extra)},"
                     f"{fmt(s.res.cov if s.res else np.zeros((6, 6)))}")
    (out_dir / "lidar_scans.f32").write_bytes(np.concatenate([x for _, x in scans]).astype("<f4").tobytes())
    (out_dir / "lidar_odom.csv").write_text("\n".join(lines) + "\n")
    print(f"wrote lidar_scans.f32, lidar_odom.csv ({n} scans, {sum(len(x) for _, x in scans)} points)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "ros2/loc_eskf/test/golden")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    filter_golden(a.out_dir / "golden.csv")
    localizer_golden(a.out_dir / "localizer.csv")
    filter_clone_golden(a.out_dir / "golden_clone.csv")
    localizer_lidar_golden(a.out_dir / "localizer_lidar.csv")
    lidar_golden(a.out_dir)


if __name__ == "__main__":
    main()
