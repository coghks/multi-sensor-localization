"""SO(3) helpers for the ESKF (numpy only).

Conventions
  * Quaternion order (x, y, z, w), Hamilton product, same as time_buffer.slerp and ROS.
  * q / R map body -> world: x_w = R_wb x_b.
  * Rotation vector phi = angle * axis, Exp: so(3) -> SO(3), Log: SO(3) -> so(3).
  * Attitude error is the *local* (right) perturbation R = R_hat Exp(dtheta): dtheta is
    expressed in the body frame, so the gyro (a body-frame sensor) enters it directly.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-8


def skew(v) -> np.ndarray:
    x, y, z = np.asarray(v, float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def vee(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def exp(phi) -> np.ndarray:
    """Rodrigues: R = I + sin(th)/th K + (1-cos(th))/th^2 K^2."""
    phi = np.asarray(phi, float)
    th = np.linalg.norm(phi)
    K = skew(phi)
    if th < _EPS:                       # 2nd-order Taylor, keeps R orthonormal to O(th^3)
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


def log(R: np.ndarray) -> np.ndarray:
    """Inverse of exp, angle in [0, pi]. Stable near 0 and near pi."""
    R = np.asarray(R, float)
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-6:
        return vee(R - R.T) / 2         # sin(th)/th -> 1
    if np.pi - th < 1e-4:               # sin(th) -> 0: read the axis from R + I = 2 a a^T
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        a = B[:, i] / np.sqrt(B[i, i])
        a /= np.linalg.norm(a)
        # sign: pick the one whose small residual matches the antisymmetric part
        if vee(R - R.T) @ a < 0:
            a = -a
        return th * a
    return th / (2 * np.sin(th)) * vee(R - R.T)


def right_jacobian(phi) -> np.ndarray:
    """Jr(phi): Exp(phi + d) ~= Exp(phi) Exp(Jr(phi) d)."""
    phi = np.asarray(phi, float)
    th = np.linalg.norm(phi)
    K = skew(phi)
    if th < 1e-5:
        return np.eye(3) - 0.5 * K + K @ K / 6
    return (np.eye(3) - (1 - np.cos(th)) / th**2 * K
            + (th - np.sin(th)) / th**3 * K @ K)


def right_jacobian_inv(phi) -> np.ndarray:
    phi = np.asarray(phi, float)
    th = np.linalg.norm(phi)
    K = skew(phi)
    if th < 1e-5:
        return np.eye(3) + 0.5 * K + K @ K / 12
    return (np.eye(3) + 0.5 * K
            + (1 / th**2 - (1 + np.cos(th)) / (2 * th * np.sin(th))) * K @ K)


# ---------------------------------------------------------------- quaternions (x, y, z, w)

def quat_mul(a, b) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def quat_exp(phi) -> np.ndarray:
    phi = np.asarray(phi, float)
    th = np.linalg.norm(phi)
    if th < _EPS:
        q = np.array([*(0.5 * phi), 1.0])
        return q / np.linalg.norm(q)
    return np.array([*(np.sin(th / 2) / th * phi), np.cos(th / 2)])


def quat_to_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R) -> np.ndarray:
    """Positive-w representative (q and -q are the same rotation)."""
    return quat_canon(quat_exp(log(R)))


def quat_canon(q) -> np.ndarray:
    q = np.asarray(q, float) / np.linalg.norm(q)
    return -q if q[3] < 0 else q
