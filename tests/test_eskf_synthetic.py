"""Weeks 5-6 completion criterion: stationary / straight / rotation synthetic runs.

Filter and data use the same noise model, so the filter must be consistent:
errors inside their sigmas (NEES ~ 15, NIS ~ 3 on average) and the states that the
motion makes observable must converge.
"""
import numpy as np
import pytest

from locpy import eskf, synth

NOISE = eskf.NoiseParams()
BA0, BG0 = [0.05, -0.03, 0.04], [0.002, -0.001, 0.003]
DEG = np.pi / 180


def run(kind, seed, T=60.0, **kw):
    tr = synth.make_truth(kind, T=T)
    sd = synth.make_sensors(tr, NOISE, BA0, BG0, seed=seed, **{k: v for k, v in kw.items()
                                                                 if k in ("outage", "lever_arm")})
    return synth.run_filter(sd, synth.default_P0(), NOISE, seed=1000 + seed,
                            lever_arm=kw.get("lever_arm", (0, 0, 0)))


@pytest.fixture(scope="module", params=["still", "straight", "circle"])
def mc(request):
    return request.param, [run(request.param, s) for s in range(4)]


def test_consistent_nees_and_nis(mc):
    kind, runs = mc
    nees = np.mean([r["nees"][100:].mean() for r in runs])
    nis = np.mean([r["nis"].mean() for r in runs])
    assert 10 < nees < 22, (kind, nees)          # 15 states
    assert 2.0 < nis < 4.0, (kind, nis)          # 3-D measurement


def test_errors_inside_3_sigma(mc):
    kind, runs = mc
    inside = np.mean([(np.abs(r["err"]) < 3 * r["sig"]).mean() for r in runs])
    assert inside > 0.97, (kind, inside)


def test_position_tracks_gnss(mc):
    kind, runs = mc
    for r in runs:
        assert np.all(np.abs(r["err"][-1, 0:3]) < 2.0)


def test_observability_matches_motion(mc):
    kind, runs = mc
    s = np.mean([r["sig"][-1] for r in runs], axis=0)
    yaw0 = 10 * DEG
    if kind == "still":
        assert s[8] > 0.9 * yaw0                   # yaw: unobservable when parked
        assert s[11] < 0.01                        # accel bias z: gravity axis, found
    if kind == "circle":
        # steady turn: yaw error and body-x accel bias both look like a constant
        # along-track accel error (f_y * dyaw vs ba_x), so yaw only partly resolves
        assert s[8] < 0.7 * yaw0
        assert s[14] < 0.2 * 0.005                 # gyro bias z found (5x smaller)
    if kind == "straight":
        assert s[8] < 3 * DEG                      # yaw found by accelerating


def test_outage_grows_position_sigma():
    r = run("straight", 0, T=60.0, outage=(30, 45))
    i30, i45 = 3000, 4499
    assert r["sig"][i45, 0] > 2 * r["sig"][i30, 0]
    assert (np.abs(r["err"]) < 3 * r["sig"]).mean() > 0.97


def test_lever_arm_consistent_when_modelled():
    r = run("circle", 7, lever_arm=(0.0, 0.0, 1.5))
    assert 2.0 < r["nis"].mean() < 4.5
