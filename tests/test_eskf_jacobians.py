"""Step 2: analytic F must match finite differences of propagate_nominal()."""
import numpy as np
import pytest

from locpy import eskf, so3

G = 9.79


def random_case(seed):
    rng = np.random.default_rng(seed)
    x = eskf.NominalState(p=rng.normal(0, 10, 3), v=rng.normal(0, 5, 3),
                          q=so3.R_to_quat(so3.exp(rng.normal(0, 1, 3))),
                          ba=rng.normal(0, 0.1, 3), bg=rng.normal(0, 0.01, 3))
    w0, w1 = rng.normal(0, 0.5, 3), rng.normal(0, 0.5, 3)
    f0 = rng.normal(0, 1, 3) + [0, 0, G]
    f1 = f0 + rng.normal(0, 0.5, 3)
    return x, w0, f0, w1, f1


def numeric_F(x, w0, f0, w1, f1, dt, scheme, eps=1e-6):
    F = np.zeros((15, 15))
    for j in range(15):
        cols = []
        for s in (+1, -1):
            d = np.zeros(15)
            d[j] = s * eps
            xt = eskf.inject(x, d)
            n1 = eskf.propagate_nominal(x, w0, f0, w1, f1, dt, G, scheme)
            t1 = eskf.propagate_nominal(xt, w0, f0, w1, f1, dt, G, scheme)
            cols.append(eskf.difference(t1, n1))
        F[:, j] = (cols[0] - cols[1]) / (2 * eps)
    return F


@pytest.mark.parametrize("scheme", ["midpoint", "euler"])
@pytest.mark.parametrize("dt", [0.005, 0.1, 1.0])
@pytest.mark.parametrize("seed", range(4))
def test_F_matches_finite_difference(scheme, dt, seed):
    x, w0, f0, w1, f1 = random_case(seed)
    Fa = eskf.error_jacobians(x, w0, f0, w1, f1, dt, scheme)
    Fn = numeric_F(x, w0, f0, w1, f1, dt, scheme)
    assert np.allclose(Fa, Fn, atol=1e-7 * max(1.0, dt * dt * 20)), np.abs(Fa - Fn).max()


def test_inject_difference_roundtrip():
    x, *_ = random_case(9)
    dx = np.random.default_rng(1).normal(0, 0.1, 15)
    assert np.allclose(eskf.difference(eskf.inject(x, dx), x), dx, atol=1e-12)


def test_gnss_H_with_lever_arm_matches_finite_difference():
    x, *_ = random_case(5)
    f = eskf.ESKF(x, np.eye(15), lever_arm=[0.5, -0.2, 1.2])
    R, l = x.R, f.lever
    Ha = np.zeros((3, 15)); Ha[:, :3] = np.eye(3); Ha[:, 6:9] = -R @ so3.skew(l)
    eps, Hn = 1e-6, np.zeros((3, 15))
    for j in range(15):
        d = np.zeros(15); d[j] = eps
        xp, xm = eskf.inject(x, d), eskf.inject(x, -d)
        Hn[:, j] = ((xp.p + xp.R @ l) - (xm.p + xm.R @ l)) / (2 * eps)
    assert np.allclose(Ha, Hn, atol=1e-8)


@pytest.mark.parametrize("yaw", [0.0, -0.3])
def test_nhc_H_matches_finite_difference(yaw):
    x, *_ = random_case(3)
    f = eskf.ESKF(x, np.eye(15))
    _, Ha = f.nhc_model(yaw)
    C = np.array([[-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    eps, Hn = 1e-6, np.zeros((2, 15))
    for j in range(15):
        d = np.zeros(15); d[j] = eps
        xp, xm = eskf.inject(x, d), eskf.inject(x, -d)
        Hn[:, j] = C @ (xp.R.T @ xp.v - xm.R.T @ xm.v) / (2 * eps)
    assert np.allclose(Ha, Hn, atol=1e-7)
