"""IE ground-truth text parser (Medium-Urban-1 UrbanNav_TST_GT_raw.txt format) and Q runs."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "audit"))
from urbannav_gt_txt_audit import enu_vel, parse_gt_txt, runs  # noqa: E402

HEAD = [
    "      UTCTime       Week   GPSTime         Latitude        Longitude        H-Ell VelBdyX VelBdyY VelBdyZ AccBdyX AccBdyY AccBdyZ           Roll          Pitch        Heading Q",
    "        (sec)    (weeks)     (sec)       (+/-D M S)       (+/-D M S)          (m)   (m/s)   (m/s)   (m/s) (m/s^2) (m/s^2) (m/s^2)          (deg)          (deg)          (deg)  ",
    "1621218776.00 2158.00000  95594.00   22 18 04.31949  114 10 44.60559        3.471  -0.000  -0.000  -0.011   0.127   0.144   0.088  -1.7380961194   0.4408681050 -132.534460448 2",
    "1621218786.00 2158.00000  95604.00   22 18 04.18249  114 10 44.43134        3.358   0.075   3.778  -0.021  -0.435   0.643  -0.105  -1.1529973486   0.8302559522 -131.839519938 3",
    "1621218787.00 2158.00000  95605.00  -22 18 04.09941 -114 10 44.32355        3.358   0.163   4.027  -0.038   1.067   0.160   0.058  -1.3285974537   0.5668214171 -130.477541963 3",
]


def test_parse_matches_bag_values():
    gt = parse_gt_txt(HEAD)
    assert gt["UTCTime"].size == 3
    assert abs(gt["Latitude"][0] - 22.3011998583333) < 1e-9   # bag INSPVAX first message
    assert abs(gt["Longitude"][0] - 114.179057108333) < 1e-9
    assert gt["H-Ell"][0] == 3.471 and gt["Q"][1] == 3
    assert gt["Latitude"][2] < 0 and gt["Longitude"][2] < 0   # sign of D applies to M, S
    gps = 315964800 + gt["Week"] * 604800 + gt["GPSTime"]
    assert np.allclose(gps - gt["UTCTime"], 18)


def test_runs():
    t = np.arange(7.0)
    q = np.array([2, 2, 3, 3, 3, 2, 1])
    assert runs(t, q) == [(0.0, 1.0, 2, 2), (2.0, 4.0, 3, 3), (5.0, 5.0, 2, 1), (6.0, 6.0, 1, 1)]


def test_enu_vel_heading():
    t = np.arange(20.0)
    lat0, lon0 = 22.3, 114.18
    # 5 m/s toward azimuth 225 deg (south-west)
    ve, vn = -5 / np.sqrt(2), -5 / np.sqrt(2)
    lat = lat0 + np.degrees(vn * t / 6378137.0)
    lon = lon0 + np.degrees(ve * t / (6378137.0 * np.cos(np.radians(lat0))))
    e, n, u = enu_vel(t, lat, lon, np.zeros_like(t))
    assert np.allclose(e, ve, atol=1e-3) and np.allclose(n, vn, atol=1e-3) and np.allclose(u, 0)
