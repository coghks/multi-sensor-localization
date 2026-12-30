"""Offline runner (locpy.offline) on synthetic data written in the converter's conventions.

Truth from locpy.synth is turned into what the converted bag holds: IMU in imu_link (RFU),
GT attitude as SPAN roll/pitch/azimuth (NovAtel Z-X-Y, RFU body), GNSS antenna ENU.
If any frame convention were flipped, yaw or position would be off by tens of degrees/m.
"""
import numpy as np
import pytest

from locpy import eskf, offline, synth
from locpy.preprocess import imu_to_base

R_BI = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])     # base_link_T_imu_link (RFU -> FLU)


def span_rpy(R_enu_span):
    """Inverse of offline.span_attitude."""
    p = np.arcsin(R_enu_span[2, 1])
    psi = np.arctan2(-R_enu_span[0, 1], R_enu_span[1, 1])
    r = np.arctan2(-R_enu_span[2, 0], R_enu_span[2, 2])
    return np.degrees(r), np.degrees(p), -np.degrees(psi)


def test_span_rpy_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r, p, az = rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(-180, 180)
        assert np.allclose(span_rpy(offline.span_attitude(r, p, az)), (r, p, az))


def test_gravity_hong_kong():
    assert abs(offline.normal_gravity(22.3) - 9.7876) < 1e-3


def converted_inputs(kind, T=60.0, lever=(0.0, 0.0, 0.0), seed=0):
    noise = eskf.NoiseParams()
    tr = synth.make_truth(kind, T=T)
    sd = synth.make_sensors(tr, noise, [0.03, -0.02, 0.05], [0.001, -0.002, 0.003],
                            gnss_sigma=2.0, lever_arm=lever, seed=seed)
    # what the bag / csv would hold
    w_imu, f_imu = sd.w_m @ R_BI, sd.f_m @ R_BI                 # R_bi^T applied row-wise
    R_span = np.einsum("nij,jk->nik", tr.R, R_BI)              # R_enu_span = R_enu_base R_base_span
    rpy = np.array([span_rpy(R) for R in R_span])
    gt = {"t_host": tr.t[::10] + 1e9, "e": tr.p[::10, 0], "n": tr.p[::10, 1],
          "u": tr.p[::10, 2], "ve": tr.v[::10, 0], "vn": tr.v[::10, 1], "vu": tr.v[::10, 2],
          "roll_deg": rpy[::10, 0], "pitch_deg": rpy[::10, 1], "azimuth_deg": rpy[::10, 2]}
    # reader side
    w, f = imu_to_base(R_BI, w_imu, f_imu)
    gt_t, gt_p, gt_v, gt_R = offline.gt_to_base(gt, R_BI.T)   # span = imu axes
    return offline.Inputs(imu_t=tr.t + 1e9, w=w, f=f, gnss_t=tr.t[sd.gnss_idx] + 1e9,
                          gnss_p=sd.gnss, gnss_cov=np.full((len(sd.gnss_idx), 3), 4.0),
                          gt_t=gt_t, gt_p=gt_p, gt_v=gt_v, gt_R=gt_R,
                          lever=np.asarray(lever, float), g=9.79)


def test_gt_conventions_roundtrip():
    tr = synth.make_truth("circle", T=10.0)
    inp = converted_inputs("circle", T=10.0)
    assert np.allclose(inp.gt_R, tr.R[::10], atol=1e-9)


@pytest.mark.parametrize("kind", ["straight", "circle"])
def test_offline_beats_gnss(kind):
    inp = converted_inputs(kind, lever=(0.8, 0.0, -0.3))
    o = offline.Options(sigma_h_min=2.0, sigma_v_min=2.0, noise=eskf.NoiseParams())
    r = offline.run(inp, o)
    ev = offline.evaluate(inp, r)
    assert ev["h"][0] < 0.8 * ev["gnss_h"][0], (ev["h"], ev["gnss_h"])
    assert ev["yaw_deg"][0] < 3.0
    assert ev["h_in3sig"] > 0.95 and ev["yaw_in3sig"] > 0.95
    assert r["gnss_used"].all()


def test_gate_rejects_outlier():
    inp = converted_inputs("straight")
    inp.gnss_p[30] += [40.0, 0, 0]                              # one multipath jump
    o = offline.Options(sigma_v_min=2.0, noise=eskf.NoiseParams())
    r = offline.run(inp, o)
    assert r["gnss_used"].sum() == len(r["gnss_used"]) - 1
    assert not r["gnss_used"][r["gnss_t"] == inp.gnss_t[30]][0]


def test_static_init_sets_gyro_bias():
    inp = converted_inputs("still")
    r = offline.run(inp, offline.Options(static_init=10.0, noise=eskf.NoiseParams()))
    assert np.allclose(r["x0"].bg, [0.001, -0.002, 0.003], atol=3e-4)


# ---- end to end through a real converted bag (converter test fixture) ----------------------
def test_load_converted_bag_and_run(tmp_path_factory):
    pytest.importorskip("rosbags")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import test_urbannav_convert_mu1 as mu1
    out = mu1.converted.__wrapped__(tmp_path_factory)        # synthetic MU1-style bag: SW 5 m/s
    cfg = __import__("yaml").safe_load(mu1.CFG)
    inp = offline.load_bag(out, cfg)
    assert np.allclose(inp.lever, [0.86, 0.0, -0.31])          # imu (0, .86, -.31) RFU -> FLU
    assert np.allclose(inp.f.mean(0), [0, 0, 9.79])
    yaw = np.degrees(offline.yaw_of(inp.gt_R[0]))             # azimuth -135 (CW from N)
    assert abs(np.degrees(offline.wrap(np.radians(yaw - (90 - mu1.AZ))))) < 1e-6
    inp.lever = np.zeros(3)                  # fixture's NMEA positions are at the IMU, not the antenna
    r = offline.run(inp, offline.Options(sigma_h_min=1.0, sigma_v_min=3.0))
    ev = offline.evaluate(inp, r)
    assert len(r["gnss_t"]) == 6 and r["gnss_used"].all()     # 7 fixes, first is at t0
    assert ev["h"][2] < 0.5                                    # constant-velocity track held
    assert ev["yaw_deg"][2] < 1.0


@pytest.mark.parametrize("kind", ["straight", "circle"])
def test_nhc_outage_drift(kind):
    """NHC removes lateral/vertical drift. Along-track drift (accel bias vs pitch,
    unobservable on a straight road) stays: that needs wheel odometry. When turning,
    along-track becomes lateral over time, so the circle drift collapses."""
    inp = converted_inputs(kind, T=90.0, seed=2)
    base = dict(sigma_v_min=2.0, noise=eskf.NoiseParams(), outage=(40, 85))
    r0 = offline.run(inp, offline.Options(**base))
    r1 = offline.run(inp, offline.Options(nhc_sigma=0.1, **base))
    win = (60, 85)
    e0 = offline.evaluate(inp, r0, win)["h"][2]
    e1 = offline.evaluate(inp, r1, win)["h"][2]
    if kind == "circle":
        assert e1 < 0.2 * e0, (e0, e1)
    else:
        assert e1 < 1.2 * e0, (e0, e1)
        i = int(np.searchsorted(r1["t"] - r1["t"][0], 84.0))    # still in the outage
        assert r1["sig"][i, 2] < 0.2 * r0["sig"][i, 2]         # vertical held by NHC
    assert offline.evaluate(inp, r1, win)["h_in3sig"] > 0.95


def test_nhc_yaw_of_a_twisted_imu():
    """IMU mounted 1.5 deg to the left: the car drives along -1.5 deg in base_link. With that
    direction given, the filter must do exactly as well as with a straight IMU (same noise, seen
    in other axes); a plain NHC turns the yaw by the mounting angle instead."""
    a = np.radians(-1.5)
    X = offline.rot_z(-a)                                      # base axes in the car frame

    def yaw_error(twist, nhc_yaw):
        inp = converted_inputs("circle", T=90.0, seed=2)
        if twist:
            inp.w, inp.f, inp.gt_R, inp.lever = inp.w @ X, inp.f @ X, inp.gt_R @ X, X.T @ inp.lever
        o = offline.Options(sigma_v_min=2.0, noise=eskf.NoiseParams(), nhc_sigma=0.05, nhc_yaw=nhc_yaw)
        return np.degrees(np.median(offline.evaluate(inp, offline.run(inp, o), (30, 90))["dyaw"]))

    straight = yaw_error(False, 0.0)
    assert yaw_error(True, a) == pytest.approx(straight, abs=0.01)
    assert yaw_error(True, 0.0) == pytest.approx(straight - 1.5, abs=0.2)


def test_gate_lockout_recovers():
    """A filter that is wrong (here: started 30 m off with small P) would reject every
    fix forever; after max_reject rejections it must re-acquire GNSS."""
    inp = converted_inputs("straight", T=60.0)
    inp.gt_p = inp.gt_p + [30.0, 0, 0]                 # initial state 30 m off (GT used for init)
    o = dict(sigma_v_min=2.0, noise=eskf.NoiseParams(), P0_sigma=(0.5, 0.3, 1, 5, 0.1, 0.01))
    locked = offline.run(inp, offline.Options(max_reject=0, **o))
    rec = offline.run(inp, offline.Options(max_reject=5, **o))
    assert locked["gnss_used"].sum() < 5
    assert rec["gnss_used"][10:].all()
    inp.gt_p = inp.gt_p - [30.0, 0, 0]
    assert offline.evaluate(inp, rec, (20, 60))["h"][0] < 3.0


def parked_then_circle(T=80.0, rate=100.0, t_go=20.0, V=5.0, r=20.0, g=9.79):
    """Stand still until t_go, speed up smoothly to V over 5 s while starting a turn of
    radius r. Yaw rate = V(t)/r. Integrated on a fine grid (truth error ~1e-4 m)."""
    t = np.arange(0.0, T + 1e-9, 1.0 / rate)
    x = np.clip((t - t_go) / 5.0, 0, 1)
    Vt = V * 0.5 * (1 - np.cos(np.pi * x))
    dV = np.where((x > 0) & (x < 1), V * 0.5 * np.pi / 5.0 * np.sin(np.pi * x), 0.0)
    om = Vt / r
    dt = 1.0 / rate
    psi = np.r_[0, np.cumsum(0.5 * (om[1:] + om[:-1]) * dt)]
    c, s_ = np.cos(psi), np.sin(psi)
    v = np.stack([Vt * c, Vt * s_, 0 * t], 1)
    a = np.stack([dV * c - Vt * om * s_, dV * s_ + Vt * om * c, 0 * t], 1)
    p = np.r_[[np.zeros(3)], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt, 0)]
    R = np.array([synth._rz(ps) for ps in psi])
    w = np.stack([0 * t, 0 * t, om], 1)
    f = np.einsum("nji,nj->ni", R, a - [0, 0, -g])
    return synth.Truth(t, p, v, R, w, f)


def test_detect_static_and_zupt_protects_yaw():
    """Parked 20 s while GNSS jumps 15 m (urban start), then drive off in a turn."""
    noise = eskf.NoiseParams()
    tr = parked_then_circle()
    sd = synth.make_sensors(tr, noise, [0.03, -0.02, 0.05], [0.001, -0.002, 0.003],
                            gnss_sigma=2.0, seed=4)
    jump = (tr.t[sd.gnss_idx] < 20)
    sd.gnss[jump] += np.random.default_rng(0).normal(0, 15, (jump.sum(), 3)) * [1, 1, 0]
    # synthetic accel noise is 0.2 m/s^2 per sample (vs ~0.01 for the Xsens at rest)
    thr = dict(static_gyro_thr=0.01, static_acc_std_thr=0.3)
    static = offline.detect_static(tr.t, sd.w_m, sd.f_m, gyro_thr=0.01, acc_std_thr=0.3)
    assert static[(tr.t > 2) & (tr.t < 19.5)].mean() > 0.95
    assert not static[tr.t > 24].any()
    R_span = np.einsum("nij,jk->nik", tr.R, R_BI)
    rpy = np.array([span_rpy(R) for R in R_span])
    gt = {"t_host": tr.t[::10], "e": tr.p[::10, 0], "n": tr.p[::10, 1], "u": tr.p[::10, 2],
          "ve": tr.v[::10, 0], "vn": tr.v[::10, 1], "vu": tr.v[::10, 2],
          "roll_deg": rpy[::10, 0], "pitch_deg": rpy[::10, 1], "azimuth_deg": rpy[::10, 2]}
    gt_t, gt_p, gt_v, gt_R = offline.gt_to_base(gt, R_BI.T)
    inp = offline.Inputs(imu_t=tr.t, w=sd.w_m, f=sd.f_m, gnss_t=tr.t[sd.gnss_idx],
                         gnss_p=sd.gnss, gnss_cov=np.full((len(sd.gnss_idx), 3), 4.0),
                         gt_t=gt_t, gt_p=gt_p, gt_v=gt_v, gt_R=gt_R, g=9.79)
    base = dict(sigma_v_min=2.0, noise=noise, nhc_sigma=0.2, nhc_min_speed=0.5)
    r_n = offline.run(inp, offline.Options(**base))
    r_z = offline.run(inp, offline.Options(zupt_sigma=0.02, **thr, **base))
    yaw_n = offline.evaluate(inp, r_n, (25, 80))["yaw_deg"][2]
    yaw_z = offline.evaluate(inp, r_z, (25, 80))["yaw_deg"][2]
    assert yaw_z < 5.0
    assert yaw_z < 0.5 * yaw_n
