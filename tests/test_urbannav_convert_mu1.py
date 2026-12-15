"""Converter, Medium-Urban-1 mode: synthetic ROS 1 bag + NMEA zip with planted values.

Planted: host = UTC (Delta 0), INSPVAX altitude ellipsoidal (undulation 0), INSPVAX
north/east velocity = body forward/right, heading -135 deg at 5 m/s, F9P-like NMEA with
N = -1.6, MSL 6.6 (-> ellipsoid 5.0), GST sigma lat 1.5 / lon 1.2 / alt 3.0, a 3 s outage.
"""
import csv
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

rosbags = pytest.importorskip("rosbags")
from rosbags.highlevel import AnyReader  # noqa: E402
from rosbags.rosbag1 import Writer  # noqa: E402
from rosbags.typesys import Stores, get_types_from_msg, get_typestore  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_nmea_gga_audit import nmea  # noqa: E402

T0 = 1621218776            # 2021-05-17 02:32:56 UTC
WEEK, SOW0 = 2158, 95594   # GPS = UTC + 18
LAT0, LON0, H, AZ, V = 22.3012, 114.179, 3.0, -135.0, 5.0
CH = """novatel_msgs/CommonHeader header
uint32 ins_status
uint32 position_type
float64 latitude
float64 longitude
float64 altitude
float32 undulation
float64 north_velocity
float64 east_velocity
float64 up_velocity
float64 roll
float64 pitch
float64 azimuth
float32 latitude_std
float32 longitude_std
float32 altitude_std
float32 north_velocity_std
float32 east_velocity_std
float32 up_velocity_std
float32 roll_std
float32 pitch_std
float32 azimuth_std
uint32 extended_status
uint16 seconds_since_update
"""
CFG = """host_minus_utc_s: 0.0
gps_minus_utc_s: 18
gt_altitude_datum: ellipsoid
topics_in: {imu: /imu/data, lidar: /velodyne_points, ground_truth: /novatel_data/inspvax}
gnss: {nmea: f9p.nmea}
gt_fields: {north_velocity: body_forward}
extrinsics:
  base_link_T_imu_link: {R: [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], t: [0, 0, 0]}
  imu_link_T_velo_link: {R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0.28]}
  imu_link_T_gnss_link: {R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0.86, -0.31]}
  imu_link_T_span_link: {R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0]}
"""


def pos(t):
    d = V * t
    n, e = d * math.cos(math.radians(AZ)), d * math.sin(math.radians(AZ))
    return (LAT0 + math.degrees(n / 6378137.0),
            LON0 + math.degrees(e / (6378137.0 * math.cos(math.radians(LAT0)))))


def ddmm(x, w):
    d = int(x)
    return f"{d * 100 + (x - d) * 60:0{w}.6f}"


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mu1")
    ts = get_typestore(Stores.ROS1_NOETIC)
    ts.register(get_types_from_msg("uint32 gps_week\nuint32 gps_week_seconds", "novatel_msgs/msg/CommonHeader"))
    ts.register(get_types_from_msg(CH, "novatel_msgs/msg/INSPVAX"))
    Tt = ts.types
    bag = tmp / "in.bag"
    with Writer(bag) as w:
        ci = w.add_connection("/imu/data", "sensor_msgs/msg/Imu", typestore=ts)
        cg = w.add_connection("/novatel_data/inspvax", "novatel_msgs/msg/INSPVAX", typestore=ts)
        msgs = []
        for k in range(0, 400 * 10):
            t = k / 400.0
            ns = int(round((T0 + t) * 1e9))
            st = Tt["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9)
            v3 = Tt["geometry_msgs/msg/Vector3"]
            m = Tt["sensor_msgs/msg/Imu"](
                header=Tt["std_msgs/msg/Header"](seq=k, stamp=st, frame_id="/imu"),
                orientation=Tt["geometry_msgs/msg/Quaternion"](x=0, y=0, z=0, w=1),
                orientation_covariance=np.zeros(9), angular_velocity=v3(x=0, y=0, z=0),
                angular_velocity_covariance=np.zeros(9), linear_acceleration=v3(x=0, y=0, z=9.79),
                linear_acceleration_covariance=np.zeros(9))
            msgs.append((ns + 300_000, ci, ts.serialize_ros1(m, m.__msgtype__)))
        for s in range(10):
            la, lo = pos(s)
            m = Tt["novatel_msgs/msg/INSPVAX"](
                header=Tt["novatel_msgs/msg/CommonHeader"](gps_week=WEEK, gps_week_seconds=(SOW0 + s) * 1000),
                ins_status=0, position_type=2, latitude=la, longitude=lo, altitude=H, undulation=0.0,
                north_velocity=V, east_velocity=0.0, up_velocity=0.0, roll=0.0, pitch=0.0, azimuth=AZ,
                latitude_std=0, longitude_std=0, altitude_std=0, north_velocity_std=0,
                east_velocity_std=0, up_velocity_std=0, roll_std=0, pitch_std=0, azimuth_std=0,
                extended_status=0, seconds_since_update=0)
            msgs.append(((T0 + s) * 10**9, cg, ts.serialize_ros1(m, m.__msgtype__)))
        for t, c, raw in sorted(msgs, key=lambda x: x[0]):
            w.write(c, t, raw)
    lines = ["\x00binary junk", nmea("GNRMC,023256.00,A,2218.07200,N,11410.74000,E,0.0,,170521,,,D,V")]
    for s in [x for x in range(10) if not 4 <= x < 7]:
        la, lo = pos(s)
        hms = f"0232{56 + s:02d}.00" if 56 + s < 60 else f"0233{56 + s - 60:02d}.00"
        lines.append(nmea(f"GNGGA,{hms},{ddmm(la, 10)},N,{ddmm(lo, 11)},E,2,12,0.6,6.6,M,-1.6,M,,0000"))
        lines.append(nmea(f"GNGST,{hms},10,2.0,1.0,45,1.5,1.2,3.0"))
    z = tmp / "gnss.zip"
    zipfile.ZipFile(z, "w").writestr("f9p.nmea", "\n".join(lines))
    cfg = tmp / "cfg.yaml"
    cfg.write_text(CFG)
    out = tmp / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/convert/urbannav_to_rosbag2.py"), "--bag", str(bag),
                        "--config", str(cfg), "--nmea", f"{z}:f9p.nmea", "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def read(out):
    res = {}
    with AnyReader([out]) as r:
        for c, t, raw in r.messages():
            res.setdefault(c.topic, []).append((t, r.deserialize(raw, c.msgtype)))
    return res


def test_gnss_from_nmea(converted):
    m = read(converted)
    fix = m["/gnss/fix"]
    assert len(fix) == 7                                   # 10 s - 3 s outage
    t, f = fix[0]
    assert f.header.stamp.sec == T0 and f.header.stamp.nanosec == 0   # GGA UTC, Delta 0
    assert t == T0 * 10**9                                 # bag time = stamp (arrival_delay 0)
    assert abs(f.altitude - 5.0) < 1e-9                    # MSL 6.6 + N -1.6
    assert np.allclose(f.position_covariance[[0, 4, 8]], [1.2**2, 1.5**2, 3.0**2])
    assert f.position_covariance_type == 2 and f.status.status == 1   # SBAS_FIX for GGA q 2
    la, lo = pos(0)
    assert abs(f.latitude - la) < 1e-7 and abs(f.longitude - lo) < 1e-7
    tr = m["/gnss/time_reference"][0][1]
    assert tr.time_ref.sec == T0 and tr.source == "nmea_gga_utc"
    assert [x[0] for x in fix] == sorted(x[0] for x in fix)


def test_ground_truth_datum_and_velocity(converted):
    rows = list(csv.DictReader(open(converted / "ground_truth.csv")))
    assert len(rows) == 10
    r = rows[3]
    assert float(r["alt_ell"]) == H and math.isnan(float(r["alt_msl"]))
    assert abs(float(r["t_utc"]) - (T0 + 3)) < 1e-6
    s = V / math.sqrt(2)
    assert abs(float(r["ve"]) + s) < 1e-9 and abs(float(r["vn"]) + s) < 1e-9   # SW at 5 m/s
    odom = read(converted)["/ground_truth/odom"][3][1]
    v = odom.twist.twist.linear
    assert abs(v.x) < 1e-9 and abs(v.y - V) < 1e-9        # span_link RFU: forward = +y
    p = odom.pose.pose.position
    # 15 m toward SW (synthetic track uses a sphere, converter WGS84 -> ~0.6 % scale)
    assert abs(math.hypot(p.x, p.y) - 15.0) < 0.15
    assert abs(math.degrees(math.atan2(p.x, p.y)) - AZ) < 0.5


def test_imu_passthrough(converted):
    imu = read(converted)["/imu/data"]
    assert len(imu) == 4000 and imu[0][1].header.frame_id == "imu_link"
