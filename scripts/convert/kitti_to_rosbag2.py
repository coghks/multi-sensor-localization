#!/usr/bin/env python3
"""KITTI Raw (extract, unsynced) -> ROS 2 bag converter.

Usage:
    python scripts/convert/kitti_to_rosbag2.py \
        --drive ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_extract \
        --calib ~/data/kitti_raw/2011_09_26 \
        --out   ~/data/bags/kitti_0005

Design decisions (docs/audit_report.md, section 2):
  * Raw is preserved. OXTS duplicates / out-of-order samples are written as-is.
    Cleaning belongs to sensor_io so the same logic runs on live sensors, and
    this bag doubles as a regression fixture for that logic.
  * header.stamp = measurement time. Bag (receive) time = when the message
    would have arrived: running max of stamps for OXTS streams, scan end for
    LiDAR. So `ros2 bag play` reproduces the arrival order, including the
    late/duplicated OXTS records.
  * LiDAR header.stamp = scan START. Each point carries `time` [s] relative to
    start, derived from azimuth (KITTI has no per-point time).
  * GNSS is written at full 100 Hz from OXTS. Degradation (rate, noise) is an
    experiment parameter and is applied downstream, not baked into the bag.

Topics:
  /imu/data            sensor_msgs/Imu          imu_link   OXTS ax..az, wx..wz
  /gnss/fix            sensor_msgs/NavSatFix    imu_link   OXTS lat/lon/alt
  /lidar/points        sensor_msgs/PointCloud2  velo_link  x y z intensity time
  /ground_truth/odom   nav_msgs/Odometry        map->imu_link (ENU, origin = first fix)
  /tf_static           tf2_msgs/TFMessage       imu_link->velo_link
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rosbags.interfaces import (Qos, QosDurability, QosHistory, QosLiveliness,
                                QosReliability, QosTime)
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

TS = get_typestore(Stores.ROS2_HUMBLE)
T = TS.types

# OXTS field indices (KITTI devkit readme, oxts/dataformat.txt)
LAT, LON, ALT, ROLL, PITCH, YAW = 0, 1, 2, 3, 4, 5
VF, VL, VU = 8, 9, 10
AX, AY, AZ = 11, 12, 13          # body frame: x fwd, y left, z up
WX, WY, WZ = 17, 18, 19          # body frame angular rate [rad/s]
POS_ACC = 23

IMU_FRAME, VELO_FRAME, MAP_FRAME = "imu_link", "velo_link", "map"


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def load_timestamps(path: Path) -> np.ndarray:
    """KITTI 'YYYY-MM-DD HH:MM:SS.fffffffff' -> int64 ns since epoch."""
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    return pd.to_datetime(lines, format="%Y-%m-%d %H:%M:%S.%f").asi8.astype(np.int64)


def load_oxts(oxts_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (stamps_ns[N], data[N, 30]) in FILE order (no sorting, no dedup)."""
    stamps = load_timestamps(oxts_dir / "timestamps.txt")
    files = sorted((oxts_dir / "data").glob("*.txt"))
    n = min(len(files), len(stamps))
    if n != len(files) or n != len(stamps):
        print(f"[warn] oxts: {len(files)} files vs {len(stamps)} stamps -> using {n}")
    data = np.array([np.loadtxt(f) for f in files[:n]])
    return stamps[:n], data


def load_velodyne(path: Path) -> np.ndarray:
    """Return float32 [M, 4] = x, y, z, reflectance. extract: .txt, sync: .bin."""
    if path.suffix == ".bin":
        return np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return pd.read_csv(path, sep=" ", header=None, dtype=np.float32).to_numpy()[:, :4]


def load_calib_rt(path: Path) -> np.ndarray:
    """Parse 'R: 9 vals' / 'T: 3 vals' into a 4x4 homogeneous matrix."""
    vals = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = v
    M = np.eye(4)
    M[:3, :3] = np.fromstring(vals["R"], sep=" ").reshape(3, 3)
    M[:3, 3] = np.fromstring(vals["T"], sep=" ")
    return M


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def invert_se3(M: np.ndarray) -> np.ndarray:
    R, t = M[:3, :3], M[:3, 3]
    Mi = np.eye(4)
    Mi[:3, :3] = R.T
    Mi[:3, 3] = -R.T @ t
    return Mi


def rot_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> (x, y, z, w). Shepperd's method."""
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return x, y, z, w


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """KITTI devkit convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll), yaw=0 -> east."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                              math.sin(pitch), math.cos(yaw), math.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


_WGS_A, _WGS_E2 = 6378137.0, 6.69437999014e-3


def geodetic_to_ecef(lat_deg, lon_deg, alt):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    N = _WGS_A / np.sqrt(1 - _WGS_E2 * np.sin(lat) ** 2)
    return np.stack([(N + alt) * np.cos(lat) * np.cos(lon),
                     (N + alt) * np.cos(lat) * np.sin(lon),
                     (N * (1 - _WGS_E2) + alt) * np.sin(lat)], axis=-1)


def geodetic_to_enu(lat, lon, alt, lat0, lon0, alt0) -> np.ndarray:
    d = geodetic_to_ecef(lat, lon, alt) - geodetic_to_ecef(lat0, lon0, alt0)
    la, lo = math.radians(lat0), math.radians(lon0)
    R = np.array([[-math.sin(lo), math.cos(lo), 0],
                  [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
                  [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]])
    return d @ R.T


def point_time_offsets(x: np.ndarray, y: np.ndarray, scan_dur_s: float,
                       rotation: str = "cw", start_az_deg: float = 180.0) -> np.ndarray:
    """Per-point time [s] since scan start, from azimuth.

    Assumption (to be verified in audit): KITTI stamps the scan when the laser
    faces forward (mid-scan), so the scan starts facing backward (180 deg).
    HDL-64E spins clockwise seen from above -> azimuth (CCW-positive) decreases.
    """
    az = np.degrees(np.arctan2(y, x))                         # (-180, 180]
    swept = (start_az_deg - az) if rotation == "cw" else (az - start_az_deg)
    frac = np.mod(swept, 360.0) / 360.0
    return (frac * scan_dur_s).astype(np.float32)


# --------------------------------------------------------------------------- #
# Message builders
# --------------------------------------------------------------------------- #
def stamp(ns: int):
    return T["builtin_interfaces/msg/Time"](sec=int(ns // 1_000_000_000),
                                            nanosec=int(ns % 1_000_000_000))


def header(ns: int, frame: str):
    return T["std_msgs/msg/Header"](stamp=stamp(ns), frame_id=frame)


def vec3(x, y, z):
    return T["geometry_msgs/msg/Vector3"](x=float(x), y=float(y), z=float(z))


def quat(q):
    return T["geometry_msgs/msg/Quaternion"](x=q[0], y=q[1], z=q[2], w=q[3])


def make_imu(ns: int, row: np.ndarray):
    ocov = np.zeros(9)
    ocov[0] = -1.0                       # ROS convention: orientation not provided
    return T["sensor_msgs/msg/Imu"](
        header=header(ns, IMU_FRAME),
        orientation=quat((0.0, 0.0, 0.0, 1.0)), orientation_covariance=ocov,
        angular_velocity=vec3(row[WX], row[WY], row[WZ]),
        angular_velocity_covariance=np.zeros(9),            # unknown
        linear_acceleration=vec3(row[AX], row[AY], row[AZ]),
        linear_acceleration_covariance=np.zeros(9))


def make_fix(ns: int, row: np.ndarray):
    St = T["sensor_msgs/msg/NavSatStatus"]
    cov = np.zeros(9)
    cov[0] = cov[4] = cov[8] = float(row[POS_ACC]) ** 2
    return T["sensor_msgs/msg/NavSatFix"](
        header=header(ns, IMU_FRAME),
        status=St(status=St.STATUS_FIX, service=St.SERVICE_GPS),
        latitude=float(row[LAT]), longitude=float(row[LON]), altitude=float(row[ALT]),
        position_covariance=cov,
        position_covariance_type=T["sensor_msgs/msg/NavSatFix"].COVARIANCE_TYPE_APPROXIMATED)


def make_odom(ns: int, row: np.ndarray, enu: np.ndarray):
    P = T["geometry_msgs/msg/Pose"](
        position=T["geometry_msgs/msg/Point"](x=float(enu[0]), y=float(enu[1]), z=float(enu[2])),
        orientation=quat(rot_to_quat(rpy_to_rot(row[ROLL], row[PITCH], row[YAW]))))
    tw = T["geometry_msgs/msg/Twist"](linear=vec3(row[VF], row[VL], row[VU]),
                                      angular=vec3(row[WX], row[WY], row[WZ]))
    return T["nav_msgs/msg/Odometry"](
        header=header(ns, MAP_FRAME), child_frame_id=IMU_FRAME,
        pose=T["geometry_msgs/msg/PoseWithCovariance"](pose=P, covariance=np.zeros(36)),
        twist=T["geometry_msgs/msg/TwistWithCovariance"](twist=tw, covariance=np.zeros(36)))


_PF = T["sensor_msgs/msg/PointField"]
_CLOUD_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                         ("intensity", "<f4"), ("time", "<f4")])
_CLOUD_FIELDS = [_PF(name=n, offset=4 * i, datatype=_PF.FLOAT32, count=1)
                 for i, n in enumerate(_CLOUD_DTYPE.names)]


def make_cloud(ns_start: int, pts: np.ndarray, t_rel: np.ndarray):
    arr = np.empty(len(pts), dtype=_CLOUD_DTYPE)
    arr["x"], arr["y"], arr["z"], arr["intensity"] = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    arr["time"] = t_rel
    return T["sensor_msgs/msg/PointCloud2"](
        header=header(ns_start, VELO_FRAME), height=1, width=len(arr),
        fields=_CLOUD_FIELDS, is_bigendian=False, point_step=_CLOUD_DTYPE.itemsize,
        row_step=_CLOUD_DTYPE.itemsize * len(arr),
        data=np.frombuffer(arr.tobytes(), dtype=np.uint8), is_dense=True)


def make_tf_static(ns: int, T_parent_child: np.ndarray, parent: str, child: str):
    t = T_parent_child[:3, 3]
    tf = T["geometry_msgs/msg/TransformStamped"](
        header=header(ns, parent), child_frame_id=child,
        transform=T["geometry_msgs/msg/Transform"](
            translation=vec3(*t), rotation=quat(rot_to_quat(T_parent_child[:3, :3]))))
    return T["tf2_msgs/msg/TFMessage"](transforms=[tf])


def arrival_times(stamps: np.ndarray) -> np.ndarray:
    """Receive time model: a record cannot be received before any earlier one.
    Running max keeps bag time monotonic while header.stamp keeps the raw
    (possibly out-of-order / duplicated) measurement time."""
    arr = np.maximum.accumulate(stamps)
    # strictly increasing so storage order == file order
    bump = np.arange(len(arr), dtype=np.int64)
    return arr + bump


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive", required=True, type=Path, help="..._drive_XXXX_extract dir")
    ap.add_argument("--calib", required=True, type=Path, help="dir with calib_imu_to_velo.txt")
    ap.add_argument("--out", required=True, type=Path, help="output bag dir (must not exist)")
    ap.add_argument("--max-scans", type=int, default=0, help="limit LiDAR scans (0 = all)")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--rotation", choices=["cw", "ccw"], default="cw")
    args = ap.parse_args()

    drive, calib, out = args.drive.expanduser(), args.calib.expanduser(), args.out.expanduser()
    if out.exists():
        sys.exit(f"output exists: {out}")

    # ---- OXTS ------------------------------------------------------------- #
    o_ns, o = load_oxts(drive / "oxts")
    o_arr = arrival_times(o_ns)
    enu = geodetic_to_enu(o[:, LAT], o[:, LON], o[:, ALT], o[0, LAT], o[0, LON], o[0, ALT])
    n_rev = int(np.sum(np.diff(o_ns) < 0))
    print(f"oxts: {len(o_ns)} samples, {n_rev} non-monotonic stamps kept as-is")

    # ---- Calibration: file gives T_velo_imu; TF needs T_imu_velo ---------- #
    T_velo_imu = load_calib_rt(calib / "calib_imu_to_velo.txt")
    T_imu_velo = invert_se3(T_velo_imu)

    # ---- LiDAR ------------------------------------------------------------ #
    vdir = drive / "velodyne_points"
    scans = []
    if not args.no_lidar:
        v_start = load_timestamps(vdir / "timestamps_start.txt")
        v_end = load_timestamps(vdir / "timestamps_end.txt")
        vfiles = sorted((vdir / "data").glob("*.txt")) or sorted((vdir / "data").glob("*.bin"))
        n = min(len(vfiles), len(v_start), len(v_end))
        if args.max_scans:
            n = min(n, args.max_scans)
        scans = list(zip(vfiles[:n], v_start[:n], v_end[:n]))
        print(f"lidar: {n} scans")

    t0 = int(min(o_ns.min(), *(s for _, s, _ in scans)) if scans else o_ns.min())

    qos_static = Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE,
                     QosDurability.TRANSIENT_LOCAL, QosTime(0, 0), QosTime(0, 0),
                     QosLiveliness.AUTOMATIC, QosTime(0, 0), False)

    with Writer(out, version=8) as w:
        c_imu = w.add_connection("/imu/data", "sensor_msgs/msg/Imu", typestore=TS)
        c_fix = w.add_connection("/gnss/fix", "sensor_msgs/msg/NavSatFix", typestore=TS)
        c_gt = w.add_connection("/ground_truth/odom", "nav_msgs/msg/Odometry", typestore=TS)
        c_tf = w.add_connection("/tf_static", "tf2_msgs/msg/TFMessage", typestore=TS,
                                offered_qos_profiles=[qos_static])
        c_pc = (w.add_connection("/lidar/points", "sensor_msgs/msg/PointCloud2", typestore=TS)
                if scans else None)

        tf = make_tf_static(t0, T_imu_velo, IMU_FRAME, VELO_FRAME)
        w.write(c_tf, t0, TS.serialize_cdr(tf, tf.__msgtype__))

        for i in range(len(o_ns)):
            ns, at = int(o_ns[i]), int(o_arr[i])
            for conn, msg in ((c_imu, make_imu(ns, o[i])), (c_fix, make_fix(ns, o[i])),
                              (c_gt, make_odom(ns, o[i], enu[i]))):
                w.write(conn, at, TS.serialize_cdr(msg, msg.__msgtype__))

        for k, (f, s, e) in enumerate(scans):
            pts = load_velodyne(f)
            t_rel = point_time_offsets(pts[:, 0], pts[:, 1], (e - s) / 1e9, args.rotation)
            msg = make_cloud(int(s), pts, t_rel)
            w.write(c_pc, int(e), TS.serialize_cdr(msg, msg.__msgtype__))   # arrives at scan end
            if (k + 1) % 20 == 0:
                print(f"  lidar {k + 1}/{len(scans)}")

    print(f"done: {out}")


if __name__ == "__main__":
    main()
