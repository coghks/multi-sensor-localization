"""scripts/figures/data_figs.py on a synthetic converted bag with planted values.

Planted: host clock = UTC + 2.29 s (IMU / GNSS / LiDAR headers), GT t_utc, yaw-rate
manoeuvres -> d3 must find +2.29 s. Two stops with roll +1 / pitch -0.5 deg and gyro z
bias -2 mrad/s. GNSS latency 100 ms, LiDAR stamp = scan end with 25 ms latency.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("rosbags")
pytest.importorskip("matplotlib")
from rosbags.rosbag2 import Writer  # noqa: E402
from rosbags.typesys import Stores, get_typestore  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))

D = 2.29
T0 = 1556456282.0  # UTC
LAT0, LON0 = 22.30, 114.18
DUR = 160.0


def yaw_rate(t):
    """stops 0-20 s and 90-105 s, turns elsewhere."""
    if t < 20 or 90 <= t < 105:
        return 0.0
    return 0.15 * math.sin(2 * math.pi * t / 37.0) + 0.08 * math.sin(2 * math.pi * t / 11.0)


def speed(t):
    return 0.0 if (t < 20 or 90 <= t < 105) else 6.0


def make_bag(tmp: Path) -> Path:
    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    bag = tmp / "synth"
    dt = 0.01
    n = int(DUR / dt)
    tt = np.arange(n) * dt
    w = np.array([yaw_rate(x) for x in tt])
    v = np.array([speed(x) for x in tt])
    yaw = np.concatenate([[0.3], 0.3 + np.cumsum(w[:-1] * dt)])
    e = np.concatenate([[0], np.cumsum(v[:-1] * np.cos(yaw[:-1]) * dt)])
    nn = np.concatenate([[0], np.cumsum(v[:-1] * np.sin(yaw[:-1]) * dt)])
    roll, pitch = math.radians(1.0), math.radians(-0.5)
    g = 9.79
    # f_b (FLU) at rest = R^T (0,0,g): roll = atan2(fy, fz), pitch = asin(-fx/g)
    fb = np.array([-g * math.sin(pitch), g * math.cos(pitch) * math.sin(roll), g * math.cos(pitch) * math.cos(roll)])
    rng = np.random.default_rng(0)

    def stamp(sec):
        ns = int(round(sec * 1e9))
        return T["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9), ns

    msgs = []
    with Writer(bag, version=8) as wr:
        ci = wr.add_connection("/imu/data", "sensor_msgs/msg/Imu", typestore=ts)
        cf = wr.add_connection("/gnss/fix", "sensor_msgs/msg/NavSatFix", typestore=ts)
        cl = wr.add_connection("/lidar/points", "sensor_msgs/msg/PointCloud2", typestore=ts)
        v3 = T["geometry_msgs/msg/Vector3"]
        for k in range(n):
            st, ns = stamp(T0 + D + tt[k])
            # IMU RFU: base FLU (fx, fy, fz) -> imu (x_i = -y_b, y_i = x_b)
            m = T["sensor_msgs/msg/Imu"](
                header=T["std_msgs/msg/Header"](stamp=st, frame_id="imu_link"),
                orientation=T["geometry_msgs/msg/Quaternion"](x=0, y=0, z=0, w=1),
                orientation_covariance=np.zeros(9),
                angular_velocity=v3(x=0.0, y=0.0, z=w[k] - 0.002 + rng.normal(0, 0.005)),
                angular_velocity_covariance=np.zeros(9),
                linear_acceleration=v3(x=-fb[1], y=fb[0], z=fb[2]),
                linear_acceleration_covariance=np.zeros(9))
            msgs.append((ns + 500_000, ci, ts.serialize_cdr(m, m.__msgtype__)))
        for s in range(int(DUR)):
            if 120 <= s < 130:
                continue  # GNSS outage
            k = int(s / dt)
            la = LAT0 + math.degrees((nn[k] + rng.normal(0, 2)) / 6378137.0)
            lo = LON0 + math.degrees((e[k] + rng.normal(0, 2)) / (6378137.0 * math.cos(math.radians(LAT0))))
            st, ns = stamp(T0 + D + s)
            m = T["sensor_msgs/msg/NavSatFix"](
                header=T["std_msgs/msg/Header"](stamp=st, frame_id="gnss_link"),
                status=T["sensor_msgs/msg/NavSatStatus"](status=0, service=1), latitude=la, longitude=lo,
                altitude=5.0 + 3.0, position_covariance=np.zeros(9), position_covariance_type=0)
            msgs.append((ns + 100_000_000 + int(rng.uniform(0, 60e6)), cf, ts.serialize_cdr(m, m.__msgtype__)))
        for k in range(int(DUR * 10)):
            st, ns = stamp(T0 + D + 0.1 * k + 0.1)
            m = T["sensor_msgs/msg/PointCloud2"](
                header=T["std_msgs/msg/Header"](stamp=st, frame_id="velo_link"), height=1, width=0,
                fields=[], is_bigendian=False, point_step=16, row_step=0, data=np.zeros(0, np.uint8),
                is_dense=True)
            msgs.append((ns + 25_000_000, cl, ts.serialize_cdr(m, m.__msgtype__)))
        for t, c, raw in sorted(msgs, key=lambda x: x[0]):
            wr.write(c, t, raw)
    rows = ["t_host,t_utc,e,n,u,lat,lon,alt_ell,ve,vn,azimuth_deg,position_type"]
    for s in range(int(DUR)):
        k = int(s / dt)
        la = LAT0 + math.degrees(nn[k] / 6378137.0)
        lo = LON0 + math.degrees(e[k] / (6378137.0 * math.cos(math.radians(LAT0))))
        az = 90.0 - math.degrees(yaw[k])
        q = [56, 54, 53, 19][(s // 40) % 4]
        rows.append(f"{T0 + D + s},{T0 + s},{e[k]},{nn[k]},0,{la},{lo},5.0,"
                    f"{v[k] * math.cos(yaw[k])},{v[k] * math.sin(yaw[k])},{az},{q}")
    (bag / "ground_truth.csv").write_text("\n".join(rows) + "\n")
    return bag


def test_data_figs(tmp_path):
    import data_figs
    bag = make_bag(tmp_path)
    cfg = tmp_path / "urbannav_synth.yaml"
    c = yaml.safe_load(open(ROOT / "config" / "urbannav_20190428.yaml"))
    cfg.write_text(yaml.safe_dump(c))
    out = tmp_path / "out"
    assert data_figs.main([str(bag), str(cfg), "--out", str(out)]) == 0
    N = yaml.safe_load(open(out / "synth_numbers.txt"))
    assert len(list(out.glob("synth_d*.png"))) == 8
    assert abs(N["d3"]["best_shift_s"] - D) <= 0.02
    assert N["d6"]["n_stops"] == 2
    assert all(abs(r - 1.0) < 0.05 for r in N["d6"]["roll_deg"])
    assert all(abs(p + 0.5) < 0.05 for p in N["d6"]["pitch_deg"])
    assert all(abs(z + 2.0) < 0.5 for z in N["d6"]["wz_mrad_s"])
    assert abs(N["d4"]["lidar"]["p50_ms"] - 25.0) < 0.5
    assert 100 <= N["d4"]["fix"]["min_ms"] < 161
    assert 9.0 <= N["d2"]["gaps_s"][0] <= 11.0
