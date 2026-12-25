import numpy as np
import pytest

from locpy import so3
from locpy.time_buffer import slerp

rng = np.random.default_rng(0)


def rand_phi(n, max_angle=np.pi - 1e-3):
    a = rng.normal(size=(n, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a * rng.uniform(0, max_angle, size=(n, 1))


@pytest.mark.parametrize("phi", list(rand_phi(50)) + [np.zeros(3), np.array([1e-9, 0, 0]),
                                                     np.array([0, 0, np.pi - 1e-6]),
                                                     np.array([0.3, -0.2, 0.9]) * 1e-7])
def test_exp_log_roundtrip(phi):
    R = so3.exp(phi)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(so3.log(R), phi, atol=1e-6)


def test_log_at_pi_axis_up_to_sign():
    for ax in np.eye(3):
        phi = so3.log(so3.exp(np.pi * ax))
        assert np.isclose(np.linalg.norm(phi), np.pi)
        assert np.allclose(np.abs(phi), np.pi * ax)


def test_quat_matches_matrix_and_ros_order():
    # 90 deg about z: x_w = R x_b sends body x to world y; ROS order (x, y, z, w)
    q = so3.quat_exp([0, 0, np.pi / 2])
    assert np.allclose(q, [0, 0, np.sqrt(0.5), np.sqrt(0.5)])
    assert np.allclose(so3.quat_to_R(q) @ [1, 0, 0], [0, 1, 0])
    for phi in rand_phi(20):
        assert np.allclose(so3.quat_to_R(so3.quat_exp(phi)), so3.exp(phi), atol=1e-12)
        assert np.allclose(so3.quat_to_R(so3.R_to_quat(so3.exp(phi))), so3.exp(phi))


def test_quat_mul_is_matrix_product():
    for a, b in zip(rand_phi(10), rand_phi(10)):
        qa, qb = so3.quat_exp(a), so3.quat_exp(b)
        assert np.allclose(so3.quat_to_R(so3.quat_mul(qa, qb)),
                           so3.exp(a) @ so3.exp(b), atol=1e-12)


def test_slerp_convention_agrees():
    # time_buffer.slerp halfway between I and Exp(phi) == Exp(phi/2)
    phi = np.array([0.4, -0.1, 0.7])
    q = slerp([0, 0, 0, 1], so3.quat_exp(phi), 0.5)
    assert np.allclose(so3.quat_to_R(q), so3.exp(phi / 2), atol=1e-12)


@pytest.mark.parametrize("phi", list(rand_phi(10, 2.5)) + [np.array([1e-7, 0, 0])])
def test_right_jacobian_numeric(phi):
    # Exp(phi + d) ~= Exp(phi) Exp(Jr d)  ->  Jr column i = Log(Exp(phi)^T Exp(phi + h e_i)) / h
    h = 1e-6
    J = np.column_stack([so3.log(so3.exp(phi).T @ so3.exp(phi + h * e)) / h
                         for e in np.eye(3)])
    assert np.allclose(J, so3.right_jacobian(phi), atol=1e-5)
    assert np.allclose(so3.right_jacobian_inv(phi) @ so3.right_jacobian(phi), np.eye(3),
                       atol=1e-9)
