"""ESKF input preprocessing: IMU into base_link, GNSS geodetic -> local ENU.

IMU: base_link shares the IMU origin (config base_link_T_imu_link t = 0), so only the
rotation applies: w_b = R_bi w_i, f_b = R_bi f_i (no lever-arm w x (w x r) terms).
At rest f_b = +g * (body up) (specific force, gravity included, audit 3.6 / 4.4).

GNSS: sensor_msgs/NavSatFix altitude is WGS84 ellipsoidal (converter makes it so);
position_covariance is already E, N, U (REP-145 / NavSatFix spec) -> passes through.
The antenna lever arm (base_link_T_gnss_link t) belongs to the measurement model
h(x) = p + R_wb t_bg (weeks 5-6), not here.
"""
from __future__ import annotations

import numpy as np

_A = 6378137.0
_E2 = 6.69437999014e-3


def imu_to_base(R_bi: np.ndarray, gyro: np.ndarray, acc: np.ndarray):
    """gyro, acc: (..., 3) in imu_link -> base_link."""
    R = np.asarray(R_bi, float)
    return np.asarray(gyro, float) @ R.T, np.asarray(acc, float) @ R.T


def geodetic_to_ecef(lat_deg, lon_deg, h):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    N = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    return np.stack([(N + h) * np.cos(lat) * np.cos(lon),
                     (N + h) * np.cos(lat) * np.sin(lon),
                     (N * (1 - _E2) + h) * np.sin(lat)], axis=-1)


class LocalENU:
    """East-North-Up tangent frame at a fixed origin (lat0, lon0, ellipsoidal h0)."""

    def __init__(self, lat0: float, lon0: float, h0: float) -> None:
        self.origin = (lat0, lon0, h0)
        self._o = geodetic_to_ecef(lat0, lon0, h0)
        la, lo = np.radians(lat0), np.radians(lon0)
        self.R_enu_ecef = np.array([
            [-np.sin(lo), np.cos(lo), 0],
            [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
            [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])

    def to_enu(self, lat, lon, h) -> np.ndarray:
        return (geodetic_to_ecef(lat, lon, h) - self._o) @ self.R_enu_ecef.T
