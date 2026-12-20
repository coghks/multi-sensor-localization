"""Error-state Kalman filter (GNSS-IMU), Python reference implementation (weeks 5-6).

Frames: world = LocalENU (z up, gravity g_w = (0, 0, -g)), body = base_link (FLU at the
IMU origin; IMU samples already rotated by preprocess.imu_to_base).

Nominal state x (16 numbers)        Error state dx (15, order fixed by the slices below)
  p   world position      (3)         dp      (3)  p = p_hat + dp
  v   world velocity      (3)         dv      (3)  v = v_hat + dv
  q   body->world (x,y,z,w)(4)        dtheta  (3)  R = R_hat Exp(dtheta)   (local / body)
  ba  accel bias, body    (3)         dba     (3)
  bg  gyro bias, body     (3)         dbg     (3)

IMU model: f_m = R^T (a - g_w) + ba + n_a,  w_m = w + bg + n_g  (f = specific force:
at rest f_m = R^T (0, 0, +g), measured in audit 3.6 / 4.4).

Step 1 (this file so far): state container + nominal (noise-free) integration.
Steps 2-3 add F/G/Q covariance propagation and the GNSS update.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import so3

# error-state slices
P_, V_, TH_, BA_, BG_ = (slice(0, 3), slice(3, 6), slice(6, 9),
                         slice(9, 12), slice(12, 15))
N_ERR = 15


def _z3() -> np.ndarray:
    return np.zeros(3)


@dataclass
class NominalState:
    p: np.ndarray = field(default_factory=_z3)
    v: np.ndarray = field(default_factory=_z3)
    q: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    ba: np.ndarray = field(default_factory=_z3)
    bg: np.ndarray = field(default_factory=_z3)

    @property
    def R(self) -> np.ndarray:
        return so3.quat_to_R(self.q)

    def copy(self) -> "NominalState":
        return NominalState(self.p.copy(), self.v.copy(), self.q.copy(),
                            self.ba.copy(), self.bg.copy())


def gravity(g: float) -> np.ndarray:
    return np.array([0.0, 0.0, -g])


def propagate_nominal(x: NominalState, w0, f0, w1, f1, dt: float,
                      g: float, scheme: str = "midpoint") -> NominalState:
    """One IMU interval [t0, t1] -> new state at t1 (input x is not modified).

    Midpoint (trapezoid) scheme on body-frame inputs sampled at both ends:
      R1 = R0 Exp(((w0 + w1)/2 - bg) dt)
      a_k = R_k (f_k - ba) + g_w, a = (a0 + a1)/2
      p1 = p0 + v0 dt + a dt^2 / 2,  v1 = v0 + a dt
    Exact for constant body rate + constant world acceleration; error O(dt^3) per step
    otherwise.
    scheme="euler": first-order reference, uses only (w0, f0) and R0 (a = a0). Kept to
    show the integration error the midpoint scheme removes (deadreckon_demo [B]).
    """
    if scheme not in ("midpoint", "euler"):
        raise ValueError(scheme)
    gw = gravity(g)
    R0 = x.R
    if scheme == "euler":
        w1, f1 = w0, f0
    w = 0.5 * (np.asarray(w0, float) + np.asarray(w1, float)) - x.bg
    dq = so3.quat_exp(w * dt)
    q1 = so3.quat_mul(x.q, dq)
    q1 /= np.linalg.norm(q1)
    R1 = so3.quat_to_R(q1)
    a0 = R0 @ (np.asarray(f0, float) - x.ba) + gw
    a1 = R1 @ (np.asarray(f1, float) - x.ba) + gw
    a = a0 if scheme == "euler" else 0.5 * (a0 + a1)
    return NominalState(p=x.p + x.v * dt + 0.5 * a * dt * dt,
                        v=x.v + a * dt, q=q1, ba=x.ba.copy(), bg=x.bg.copy())


def integrate_imu(x0: NominalState, t, w, f, g: float,
                  scheme: str = "midpoint") -> list[NominalState]:
    """Run propagate_nominal over arrays t (N,), w (N, 3), f (N, 3). Returns N states."""
    out = [x0.copy()]
    for k in range(len(t) - 1):
        out.append(propagate_nominal(out[-1], w[k], f[k], w[k + 1], f[k + 1],
                                     float(t[k + 1] - t[k]), g, scheme))
    return out
