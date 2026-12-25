import numpy as np

from locpy import eskf, so3

G = 9.79
UP = np.array([0.0, 0.0, G])


def const(T, rate, w_b, f_b):
    t = np.arange(0.0, T + 1e-9, 1.0 / rate)
    return t, np.tile(w_b, (len(t), 1)), np.tile(f_b, (len(t), 1))


def test_stationary_level_stays_put():
    t, w, f = const(100.0, 100, np.zeros(3), UP)
    x = eskf.integrate_imu(eskf.NominalState(), t, w, f, G)[-1]
    assert np.allclose(x.p, 0, atol=1e-9) and np.allclose(x.v, 0, atol=1e-9)


def test_stationary_tilted_stays_put():
    R = so3.exp([0.03, -0.02, 1.0])                # rolled, pitched, any yaw
    t, w, f = const(50.0, 100, np.zeros(3), R.T @ UP)
    x0 = eskf.NominalState(q=so3.R_to_quat(R))
    x = eskf.integrate_imu(x0, t, w, f, G)[-1]
    assert np.linalg.norm(x.p) < 1e-8


def test_bias_is_subtracted():
    ba, bg = np.array([0.1, -0.05, 0.02]), np.array([0.0017, 0, -0.002])
    t, w, f = const(30.0, 100, bg, UP + ba)
    x = eskf.integrate_imu(eskf.NominalState(ba=ba, bg=bg), t, w, f, G)[-1]
    assert np.linalg.norm(x.p) < 1e-8
    assert np.allclose(x.R, np.eye(3), atol=1e-12)


def test_uncompensated_acc_bias_is_half_a_t2():
    t, w, f = const(10.0, 100, np.zeros(3), UP + [0.1, 0, 0])
    x = eskf.integrate_imu(eskf.NominalState(), t, w, f, G)[-1]
    assert np.allclose(x.p, [5.0, 0, 0], atol=1e-9)


def test_circle_midpoint_second_order():
    V, Om = 10.0, 0.1
    T = 2 * np.pi / Om
    err = {}
    for rate in (100, 200):
        for scheme in ("midpoint", "euler"):
            t, w, f = const(T, rate, [0, 0, Om], [0, V * Om, G])
            x = eskf.integrate_imu(eskf.NominalState(v=np.array([V, 0, 0])),
                                   t, w, f, G, scheme)[-1]
            tt = t[-1]
            p = np.array([V / Om * np.sin(Om * tt), V / Om * (1 - np.cos(Om * tt)), 0])
            err[scheme, rate] = np.linalg.norm(x.p - p)
    assert err["midpoint", 100] < 1e-3
    assert 3.5 < err["midpoint", 100] / err["midpoint", 200] < 4.5   # O(dt^2)
    assert 1.8 < err["euler", 100] / err["euler", 200] < 2.2         # O(dt)


def test_input_state_not_mutated():
    x0 = eskf.NominalState(v=np.array([1.0, 0, 0]))
    eskf.propagate_nominal(x0, [0, 0, 1], UP, [0, 0, 1], UP, 0.01, G)
    assert np.allclose(x0.v, [1, 0, 0]) and np.allclose(x0.q, [0, 0, 0, 1])
