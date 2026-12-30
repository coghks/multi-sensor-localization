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

Error dynamics (continuous, local attitude error):
  dp'  = dv
  dv'  = -R [f_m - ba]x dtheta - R dba - R n_a
  dth' = -[w_m - bg]x dtheta - dbg - n_g
  dba' = n_ba,  dbg' = n_bg
error_jacobians() gives the discrete F that exactly linearises propagate_nominal()
(checked against finite differences in tests/test_eskf_jacobians.py).

Step 1: state container + nominal integration.  Step 2: F, Q, covariance propagation.
Step 3: GNSS position update (with antenna lever arm), injection and reset (class ESKF).

Relative-pose updates (LiDAR odometry, weeks 9-12 S5) need the pose at the start of the interval:
clone_pose() keeps a copy of (p, R) with its 6 errors and all correlations (stochastic cloning),
P grows to 21 x 21, stored as P (15 x 15), Pxc (15 x 6), Pcc (6 x 6).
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


# ---------------------------------------------------------------------------------------
# step 2: error-state Jacobian F, process noise Q
# ---------------------------------------------------------------------------------------
@dataclass
class NoiseParams:
    """IMU noise, continuous-time densities (datasheet units).
    acc_n [m/s^2/sqrt(Hz)], gyr_n [rad/s/sqrt(Hz)]: white noise.
    acc_w [m/s^3/sqrt(Hz)], gyr_w [rad/s^2/sqrt(Hz)]: bias random walk."""
    acc_n: float = 0.02
    gyr_n: float = 1e-3
    acc_w: float = 1e-3
    gyr_w: float = 1e-5


def error_jacobians(x: NominalState, w0, f0, w1, f1, dt: float,
                    scheme: str = "midpoint") -> np.ndarray:
    """Discrete 15x15 F with dx1 = F dx0 for one propagate_nominal() step from x.

    Derivation (same scheme as propagate_nominal):
      dth1 = Exp(-w dt) dth0 - Jr(w dt) dt dbg                (w = mean rate - bg)
      a_k  = R_k (f_k - ba) + g   ->  da_k = -R_k [f_k - ba]x dth_k - R_k dba
      a    = (a0 + a1)/2 (midpoint) or a0 (euler)
      dv1  = dv0 + da dt,  dp1 = dp0 + dv0 dt + da dt^2/2
    """
    if scheme == "euler":
        w1, f1 = w0, f0
    w = 0.5 * (np.asarray(w0, float) + np.asarray(w1, float)) - x.bg
    R0 = x.R
    R1 = R0 @ so3.exp(w * dt)
    Th = so3.exp(-w * dt)                          # d dth1 / d dth0
    Bg = -so3.right_jacobian(w * dt) * dt          # d dth1 / d dbg
    A0 = -R0 @ so3.skew(np.asarray(f0, float) - x.ba)
    A1 = -R1 @ so3.skew(np.asarray(f1, float) - x.ba)
    if scheme == "euler":
        da_th, da_ba, da_bg = A0, -R0, np.zeros((3, 3))
    else:
        da_th = 0.5 * (A0 + A1 @ Th)
        da_ba = -0.5 * (R0 + R1)
        da_bg = 0.5 * A1 @ Bg
    I3 = np.eye(3)
    F = np.eye(N_ERR)
    F[P_, V_] = I3 * dt
    F[P_, TH_] = 0.5 * da_th * dt * dt
    F[P_, BA_] = 0.5 * da_ba * dt * dt
    F[P_, BG_] = 0.5 * da_bg * dt * dt
    F[V_, TH_] = da_th * dt
    F[V_, BA_] = da_ba * dt
    F[V_, BG_] = da_bg * dt
    F[TH_, TH_] = Th
    F[TH_, BG_] = Bg
    return F


def process_noise(dt: float, n: NoiseParams) -> np.ndarray:
    """Q added per step. Isotropic noise, so the rotation R n_a does not change it."""
    Q = np.zeros((N_ERR, N_ERR))
    Q[V_, V_] = np.eye(3) * n.acc_n ** 2 * dt
    Q[TH_, TH_] = np.eye(3) * n.gyr_n ** 2 * dt
    Q[BA_, BA_] = np.eye(3) * n.acc_w ** 2 * dt
    Q[BG_, BG_] = np.eye(3) * n.gyr_w ** 2 * dt
    return Q


# ---------------------------------------------------------------------------------------
# step 3: inject / difference / reset, GNSS update
# ---------------------------------------------------------------------------------------
def inject(x: NominalState, dx) -> NominalState:
    """x (+) dx: additive except attitude, q <- q (x) Exp(dtheta)."""
    dx = np.asarray(dx, float)
    q = so3.quat_mul(x.q, so3.quat_exp(dx[TH_]))
    return NominalState(p=x.p + dx[P_], v=x.v + dx[V_], q=q / np.linalg.norm(q),
                        ba=x.ba + dx[BA_], bg=x.bg + dx[BG_])


def difference(x_true: NominalState, x_nom: NominalState) -> np.ndarray:
    """x_true (-) x_nom = dx, inverse of inject (used for tests / NEES)."""
    dx = np.zeros(N_ERR)
    dx[P_] = x_true.p - x_nom.p
    dx[V_] = x_true.v - x_nom.v
    dx[TH_] = so3.log(x_nom.R.T @ x_true.R)
    dx[BA_] = x_true.ba - x_nom.ba
    dx[BG_] = x_true.bg - x_nom.bg
    return dx


def reset_jacobian(dtheta) -> np.ndarray:
    """G for dx <- 0 after injection: attitude block I - [dtheta/2]x, rest I."""
    G = np.eye(N_ERR)
    G[TH_, TH_] -= so3.skew(0.5 * np.asarray(dtheta, float))
    return G


@dataclass
class GnssUpdateInfo:
    y: np.ndarray        # innovation (3,)
    S: np.ndarray        # innovation covariance (3, 3)
    dx: np.ndarray       # injected correction (15,)
    nis: float           # y^T S^-1 y, ~chi2(3) when the filter is consistent


class ESKF:
    """15-state GNSS-IMU ESKF. Call predict() per IMU interval, update_gnss() per fix."""

    def __init__(self, x0: NominalState, P0, noise: NoiseParams | None = None,
                 g: float = 9.79, lever_arm=(0.0, 0.0, 0.0), scheme: str = "midpoint"):
        self.x = x0.copy()
        self.P = np.array(P0, float)
        self.noise = noise or NoiseParams()
        self.g = g
        self.lever = np.asarray(lever_arm, float)    # GNSS antenna in body frame
        self.scheme = scheme
        self.clone = None                            # (p, R) at clone_pose()
        self.Pxc = np.zeros((N_ERR, 0))
        self.Pcc = np.zeros((0, 0))

    def predict(self, w0, f0, w1, f1, dt: float) -> None:
        F = error_jacobians(self.x, w0, f0, w1, f1, dt, self.scheme)
        self.x = propagate_nominal(self.x, w0, f0, w1, f1, dt, self.g, self.scheme)
        self.P = F @ self.P @ F.T + process_noise(dt, self.noise)
        self.P = 0.5 * (self.P + self.P.T)
        if self.clone is not None:                   # the clone does not move: only the correlation
            self.Pxc = F @ self.Pxc

    def update(self, H, y, R_meas) -> GnssUpdateInfo:
        """Generic error-state update with innovation y = z - h(x_hat) and Jacobian H
        (d h / d dx). Joseph form, then inject and reset. With a clone, H may have 21 columns."""
        H = np.atleast_2d(np.asarray(H, float))
        if self.clone is not None:
            return self._update_with_clone(H, y, R_meas)
        y = np.atleast_1d(np.asarray(y, float))
        R_meas = np.atleast_2d(np.asarray(R_meas, float))
        S = H @ self.P @ H.T + R_meas
        K = np.linalg.solve(S, H @ self.P).T          # P H^T S^-1 (S symmetric)
        dx = K @ y
        IKH = np.eye(N_ERR) - K @ H
        P = IKH @ self.P @ IKH.T + K @ R_meas @ K.T   # Joseph form
        self.x = inject(self.x, dx)
        G = reset_jacobian(dx[TH_])
        self.P = G @ P @ G.T
        self.P = 0.5 * (self.P + self.P.T)
        return GnssUpdateInfo(y, S, dx, float(y @ np.linalg.solve(S, y)))

    def _update_with_clone(self, H, y, R_meas) -> GnssUpdateInfo:
        y = np.atleast_1d(np.asarray(y, float))
        R_meas = np.atleast_2d(np.asarray(R_meas, float))
        if H.shape[1] == N_ERR:                       # GNSS, NHC, ... see the current state only,
            H = np.hstack([H, np.zeros((len(H), 6))])  # the clone is corrected through Pxc
        P = np.block([[self.P, self.Pxc], [self.Pxc.T, self.Pcc]])
        S = H @ P @ H.T + R_meas
        K = np.linalg.solve(S, H @ P).T
        dx = K @ y
        IKH = np.eye(N_ERR + 6) - K @ H
        P = IKH @ P @ IKH.T + K @ R_meas @ K.T
        self.x = inject(self.x, dx[:N_ERR])
        pc, Rc = self.clone
        self.clone = (pc + dx[15:18], Rc @ so3.exp(dx[18:21]))
        G = np.eye(N_ERR + 6)
        G[:N_ERR, :N_ERR] = reset_jacobian(dx[TH_])
        G[18:21, 18:21] -= so3.skew(0.5 * dx[18:21])
        P = G @ P @ G.T
        P = 0.5 * (P + P.T)
        self.P, self.Pxc, self.Pcc = P[:N_ERR, :N_ERR], P[:N_ERR, N_ERR:], P[N_ERR:, N_ERR:]
        return GnssUpdateInfo(y, S, dx, float(y @ np.linalg.solve(S, y)))

    def clone_pose(self) -> None:
        """Copy the current (p, R) and its errors: dx_c = J dx, so Pxc = P J^T, Pcc = J P J^T."""
        self.clone = (self.x.p.copy(), self.x.R)
        i = np.r_[0:3, 6:9]
        self.Pxc = self.P[:, i].copy()
        self.Pcc = self.P[np.ix_(i, i)].copy()

    def inflate_position(self, var) -> None:
        """Position unknown by an extra variance (3,), shared by the clone: the motion since
        clone_pose() stays as well known as before."""
        V = np.diag(np.asarray(var, float))
        self.P[P_, P_] += V
        if self.clone is not None:
            self.Pxc[P_, 0:3] += V
            self.Pcc[0:3, 0:3] += V

    def relative_pose_model(self):
        """Motion since the clone in clone axes, dp = Rc^T (p - pc), dR = Rc^T R, and H (6 x 21) for
        the residual [dp_meas - dp, Log(dR^T dR_meas)]:
          dp  ~ dp + Rc^T (d_p - d_pc) + [dp]x d_thc
          Log ~ d_th - dR^T d_thc                    (first order in the residual)"""
        pc, Rc = self.clone
        dp, dR = Rc.T @ (self.x.p - pc), Rc.T @ self.x.R
        H = np.zeros((6, N_ERR + 6))
        H[0:3, P_] = Rc.T
        H[0:3, 15:18] = -Rc.T
        H[0:3, 18:21] = so3.skew(dp)
        H[3:6, TH_] = np.eye(3)
        H[3:6, 18:21] = -dR.T
        return dp, dR, H

    def relative_pose_nis(self, dp_meas, dR_meas, R_meas) -> float:
        dp, dR, H = self.relative_pose_model()
        y = np.r_[dp_meas - dp, so3.log(dR.T @ dR_meas)]
        P = np.block([[self.P, self.Pxc], [self.Pxc.T, self.Pcc]])
        return float(y @ np.linalg.solve(H @ P @ H.T + R_meas, y))

    def update_relative_pose(self, dp_meas, dR_meas, R_meas) -> GnssUpdateInfo:
        """LiDAR odometry motion since clone_pose(). R_meas (6 x 6): translation in clone axes,
        rotation in current body axes."""
        dp, dR, H = self.relative_pose_model()
        return self.update(H, np.r_[dp_meas - dp, so3.log(dR.T @ dR_meas)], R_meas)

    def gnss_model(self):
        """h(x) = p + R lever and its Jacobian H (3 x 15)."""
        R = self.x.R
        H = np.zeros((3, N_ERR))
        H[:, P_] = np.eye(3)
        H[:, TH_] = -R @ so3.skew(self.lever)         # R Exp(dth) l ~ R l - R [l]x dth
        return self.x.p + R @ self.lever, H

    def update_gnss(self, z, R_meas) -> GnssUpdateInfo:
        """World position of the antenna: z = p + R lever + noise."""
        R_meas = np.asarray(R_meas, float)
        if R_meas.ndim == 0:
            R_meas = np.eye(3) * R_meas
        elif R_meas.ndim == 1:
            R_meas = np.diag(R_meas)
        h, H = self.gnss_model()
        return self.update(H, np.asarray(z, float) - h, R_meas)

    def nhc_model(self, yaw: float = 0.0):
        """Non-holonomic constraint: lateral and vertical velocity of the car.
        v_b = R^T v;  with v = v_hat + dv, R = R_hat Exp(dth):
        v_b ~ v_b_hat + R_hat^T dv + [v_b_hat]x dth  -> rows y, z.
        yaw [rad]: direction of straight driving in base_link (the IMU is not mounted exactly
        along the car); the lateral row is then -sin(yaw) v_b,x + cos(yaw) v_b,y."""
        R = self.x.R
        vb = R.T @ self.x.v
        C = np.array([[-np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        H = np.zeros((2, N_ERR))
        H[:, V_] = C @ R.T
        H[:, TH_] = C @ so3.skew(vb)
        return C @ vb, H

    def update_nhc(self, sigma: float, yaw: float = 0.0) -> GnssUpdateInfo:
        """Pseudo-measurement: lateral and vertical velocity 0 (car does not slide or jump)."""
        h, H = self.nhc_model(yaw)
        return self.update(H, -h, np.eye(2) * sigma ** 2)

    def update_zero_velocity(self, sigma: float) -> GnssUpdateInfo:
        """ZUPT: world velocity = 0 while the vehicle stands still."""
        H = np.zeros((3, N_ERR))
        H[:, V_] = np.eye(3)
        return self.update(H, -self.x.v, np.eye(3) * sigma ** 2)

    def update_zero_rate(self, w_mean, sigma: float) -> GnssUpdateInfo:
        """ZARU: standing still -> true rate 0 -> gyro reading = bias. z = mean gyro over
        the still window, h = bg."""
        H = np.zeros((3, N_ERR))
        H[:, BG_] = np.eye(3)
        return self.update(H, np.asarray(w_mean, float) - self.x.bg, np.eye(3) * sigma ** 2)
