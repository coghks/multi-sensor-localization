"""1D ESKF (lecture session 3) — numbers must match the slides."""
import numpy as np

from locpy import eskf1d


def test_predict_matches_slide_table():
    f = eskf1d.ESKF1D([0, 0, 0], np.diag([4.0, 1.0, 0.01]), sig_a=0.0, sig_bw=0.0)
    f.predict(0.0, 1.0)
    assert np.allclose(f.P, [[5, 1, 0], [1, 1.01, -0.01], [0, -0.01, 0.01]])


def test_nominal_subtracts_bias():
    f = eskf1d.ESKF1D([0, 0, 0.1], np.eye(3) * 0.01)
    for _ in range(100):
        f.predict(0.1, 0.01)                         # reading = bias only -> no motion
    assert np.allclose(f.x[:2], 0, atol=1e-12)


def test_inject_quiz_6_3():
    assert np.allclose(eskf1d.inject([50, 5, 0.02], [-0.8, 0.1, 0.005]), [49.2, 5.1, 0.025])


def test_update_matches_kalman_gain_formula():
    P = np.array([[13.0, 4, 0], [4, 4, 0], [0, 0, 0.01]])  # quiz 3-2 style
    f = eskf1d.ESKF1D([0, 0, 0], P)
    info = f.update_position(6.0, 3.0)
    assert np.isclose(info.S, 22.0)
    assert np.allclose(info.K, [13 / 22, 4 / 22, 0])
    assert np.allclose(f.x, info.dx)                 # injected into a zero nominal
    assert np.allclose(f.P, f.P.T)
    assert f.P[0, 0] < 13.0


def test_bias_converges_and_is_consistent():
    r = eskf1d.simulate()
    assert abs(r["x"][-1, 2] - 0.05) < 3 * r["sd"][-1, 2] + 1e-3
    e = r["x"][:, 0] - r["p"]
    assert np.mean(np.abs(e) < 2 * r["sd"][:, 0]) > 0.9     # ~95% inside 2 sigma


def test_outage_grows_sigma_and_freezes_bias():
    r = eskf1d.simulate(outage=(60, 90))
    i0, i1 = 6000, 8999
    assert r["sd"][i1, 0] > 3 * r["sd"][i0, 0]
    assert r["x"][i0, 2] == r["x"][i1, 2]


def test_zupt_speeds_up_bias():
    still = eskf1d.simulate(motion="still")
    zupt = eskf1d.simulate(motion="still", zupt=True)
    i = 500                                          # 5 s
    assert abs(zupt["x"][i, 2] - 0.05) < abs(still["x"][i, 2] - 0.05)
