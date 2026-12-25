"""1D error-state Kalman filter with an accelerometer bias (weeks 5-6, step 2-1).

This is the example from ESKF lecture session 3 (docs/lecture/eskf_3.html), turned into
code. Same names as the slides, so each line can be checked against a slide.

  true      p, v, b            a_m = a + b + n_a   (accelerometer reading)
  nominal   p_hat, v_hat, b_hat   integrated from a_m with noise ignored
  error     dp = p - p_hat, dv = v - v_hat, db = b - b_hat

Error dynamics (slide 5, "true - nominal"):
  dp' = dp + dv*dt
  dv' = dv - db*dt - n_a*dt
  db' = db + n_b*sqrt(dt)              (bias random walk)
  -> F = [[1, dt, 0], [0, 1, -dt], [0, 0, 1]],  Q = diag(0, (sig_a*dt)^2, sig_bw^2*dt)

Cycle (slide 7): predict (nominal integrates, P = F P F^T + Q, dx stays 0)
  -> GNSS update (dx = K*y) -> inject (nominal += dx) -> reset (dx = 0).
In 1D every state is additive, so injection is a plain sum. Reset Jacobian G = I.
The 15-state version (eskf.py) only differs in the attitude part.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

H_POS = np.array([[1.0, 0.0, 0.0]])          # GNSS measures position only
H_VEL = np.array([[0.0, 1.0, 0.0]])          # zero-velocity update (ZUPT) measures velocity


def F_matrix(dt: float) -> np.ndarray:
    return np.array([[1.0, dt, 0.0],
                     [0.0, 1.0, -dt],
                     [0.0, 0.0, 1.0]])


def Q_matrix(dt: float, sig_a: float, sig_bw: float) -> np.ndarray:
    """Process noise added per step. sig_a: accel white noise [m/s^2] (per sample),
    sig_bw: bias random walk [m/s^2 / sqrt(s)]."""
    return np.diag([0.0, (sig_a * dt) ** 2, sig_bw ** 2 * dt])


@dataclass
class UpdateInfo:
    y: float           # innovation z - p_hat
    S: float           # innovation variance H P- H^T + R
    K: np.ndarray      # gain (3,)
    dx: np.ndarray     # error estimate K*y (3,) = the correction that gets injected


class ESKF1D:
    """x = nominal [p_hat, v_hat, b_hat], P = 3x3 error covariance."""

    def __init__(self, x0, P0, sig_a: float = 0.05, sig_bw: float = 1e-4):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        self.sig_a = sig_a
        self.sig_bw = sig_bw

    # -- predict ---------------------------------------------------------------------
    def predict(self, a_m: float, dt: float) -> None:
        p, v, b = self.x
        acc = a_m - b                               # nominal: subtract estimated bias
        self.x = np.array([p + v * dt + 0.5 * acc * dt * dt, v + acc * dt, b])
        F = F_matrix(dt)
        self.P = F @ self.P @ F.T + Q_matrix(dt, self.sig_a, self.sig_bw)
        # dx is not stored: after a reset it is 0, and F @ 0 = 0 (slide 8)

    # -- measurement updates -----------------------------------------------------------
    def update(self, H, z: float, sig_z: float) -> UpdateInfo:
        """Scalar measurement z = H x + noise(sig_z). update -> inject -> reset."""
        H = np.asarray(H, dtype=float).reshape(1, 3)
        y = float(z - (H @ self.x)[0])              # innovation (dx_hat = 0 before update)
        S = float((H @ self.P @ H.T)[0, 0]) + sig_z ** 2
        K = (self.P @ H.T).ravel() / S              # e.g. K_p, K_v, K_b = Cov(., dp) / S
        dx = K * y
        self.x = inject(self.x, dx)
        IKH = np.eye(3) - np.outer(K, H)
        # Joseph form: same as (I-KH)P for the optimal K, but stays symmetric/PSD
        self.P = IKH @ self.P @ IKH.T + np.outer(K, K) * sig_z ** 2
        # reset: dx <- 0. In 1D the reset Jacobian is I, so P is unchanged.
        return UpdateInfo(y, S, K, dx)

    def update_position(self, z: float, sig_z: float) -> UpdateInfo:
        """GNSS position, H = [1, 0, 0]."""
        return self.update(H_POS, z, sig_z)

    def update_zero_velocity(self, sig_v: float = 0.01) -> UpdateInfo:
        """ZUPT: 'the vehicle is standing still' used as a velocity measurement v = 0."""
        return self.update(H_VEL, 0.0, sig_v)

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P))


def inject(x_nom, dx) -> np.ndarray:
    """Nominal + error estimate (slide 9). All additive in 1D."""
    return np.asarray(x_nom, dtype=float) + np.asarray(dx, dtype=float)


# -- synthetic scenario (the same one as lecture figure e17) -----------------------------
def simulate(T: float = 120.0, dt: float = 0.01, ba: float = 0.05, sig_a: float = 0.05,
             sig_g: float = 2.0, gnss_dt: float = 1.0, seed: int = 3,
             motion: str = "sine", outage=None, P0=None, sig_bw: float = 1e-4,
             zupt: bool = False) -> dict:
    """Run the filter on synthetic truth. motion: 'sine' (0.8 sin(2 pi t/30) m/s^2) or
    'still'. outage: (t0, t1) with no GNSS. zupt: also apply v = 0 at each GNSS
    epoch (only meaningful for 'still'). Returns truth, estimates and 1-sigma."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, T + 1e-9, dt)
    a = 0.8 * np.sin(2 * np.pi * t / 30) if motion == "sine" else np.zeros_like(t)
    v = np.cumsum(a) * dt
    p = np.cumsum(v) * dt
    a_m = a + ba + rng.normal(0, sig_a, len(t))
    if P0 is None:
        P0 = np.diag([1.0, 0.1 ** 2, 0.1 ** 2])
    f = ESKF1D([0.0, 0.0, 0.0], P0, sig_a=sig_a, sig_bw=sig_bw)
    k = int(round(gnss_dt / dt))
    x = np.zeros((len(t), 3))
    sd = np.zeros((len(t), 3))
    gnss_t = []
    for i in range(len(t)):
        if i > 0:
            f.predict(a_m[i - 1], dt)
        in_outage = outage is not None and outage[0] < t[i] < outage[1]
        if i > 0 and i % k == 0 and not in_outage:
            f.update_position(p[i] + rng.normal(0, sig_g), sig_g)
            gnss_t.append(t[i])
            if zupt:
                f.update_zero_velocity()
        x[i] = f.x
        sd[i] = f.sigma
    return dict(t=t, p=p, v=v, ba=ba, x=x, sd=sd, gnss_t=np.array(gnss_t))
