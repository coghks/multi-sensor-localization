#!/usr/bin/env python3
"""UrbanNav (ROS 1 bag) -> ROS 2 bag converter.

Usage:
    python scripts/convert/urbannav_to_rosbag2.py \
        --bag    ~/data/urbannav/1/2019-04-28-20-58-02.bag \
        --config config/urbannav_20190428.yaml \
        --out    ~/data/bags/urbannav_20190428 [--camera] [--max-sec 60]

    Medium-Urban-1 (no GNSS topic in the bag; GNSS from the F9P NMEA log, report 4.7):
    python scripts/convert/urbannav_to_rosbag2.py \
        --bag    ~/data/urbannav/2/UrbanNav-HK_TST-20210517_sensors.bag \
        --config config/urbannav_mu1.yaml \
        --nmea   ~/data/urbannav/2/1_UrbanNav-HK-Medium-Urban-1.zip:UrbanNav-HK-Medium-Urban-1.ublox.f9p.nmea \
        --out    ~/data/bags/urbannav_mu1

Design decisions (docs/audit_report.md section 3; config values cite sections):
  * One clock: the recording PC's (host). IMU / LiDAR keep their header stamps.
    GNSS and ground truth carry receiver time (UTC / GPS) -> re-stamped to
    host = UTC + host_minus_utc_s. The original receiver time is kept:
      GNSS  -> /gnss/time_reference (sensor_msgs/TimeReference, time_ref = UTC)
      GT    -> ground_truth.csv (t_utc column) next to the bag
  * Bag (receive) time = the ROS 1 record time for every message, so playback
    reproduces the real arrival order and latency (INSPVAX arrives ~0.5 s after
    its epoch, 3.2.1).
  * Inputs only from input devices. /navsat/* and other NovAtel logs are the
    ground-truth device and are not written as inputs (3.5).
  * IMU orientation (Xsens AHRS, magnetometer yaw ~10 deg off) is dropped:
    orientation_covariance[0] = -1. Driver-default covariances are zeroed (3.6).
  * LiDAR clouds are passed through unchanged (20190428: x y z intensity ring, no
    per-point time; Medium-Urban-1 adds a `time` field). Whether header.stamp is scan
    start or end is UNVERIFIED (3.2, 4.2); deskew timing is decided downstream.
  * Ground truth INSPVAX -> /ground_truth/odom in map = ENU at the first epoch,
    child span_link. Attitude: R_enu_body = Rz(-azimuth) Rx(pitch) Ry(roll) for the
    SPAN RFU body (NovAtel Z-X-Y order; verify against the SPAN manual).
    Quality flags (ins_status, position_type, std) go to ground_truth.csv (3.5.1).
  * Height datum: one datum, WGS84 ellipsoid (the NavSatFix definition). u-blox fix
    altitude already is ellipsoidal (= NavPVT height). INSPVAX altitude is above mean
    sea level -> GT alt_ell = altitude + undulation (per epoch, from INSPVAX). Both
    alt_msl and undulation are kept in ground_truth.csv (3.7.1).
    Medium-Urban-1: INSPVAX altitude already IS ellipsoidal (IE H-Ell, undulation 0)
    -> config gt_altitude_datum: ellipsoid, alt_msl = NaN (4.6).
  * GT velocity: config gt_fields.north_velocity = body_forward (Medium-Urban-1, the
    bag's north/east/up are body forward/right/up, 4.6) or enu (default, 20190428).
    ground_truth.csv ve/vn/vu are always true ENU; the Odometry twist is in span_link.
  * GNSS from NMEA (config gnss.nmea, --nmea): GGA -> NavSatFix, stamp = GGA UTC +
    host_minus_utc_s, altitude = MSL + geoid separation, covariance = GST sigma^2
    (diagonal ENU). No receive time exists -> bag time = stamp + gnss.arrival_delay_s.
    Only checksum-valid sentences; GGA without a fix is skipped (4.7).

Topics:
  /imu/data              sensor_msgs/Imu            imu_link
  /lidar/points          sensor_msgs/PointCloud2    velo_link
  /gnss/fix              sensor_msgs/NavSatFix      gnss_link
  /gnss/time_reference   sensor_msgs/TimeReference  gnss_link
  /ground_truth/odom     nav_msgs/Odometry          map -> span_link
  /tf_static             tf2_msgs/TFMessage         base_link->imu_link->{velo,gnss,span}_link
  /camera/image          sensor_msgs/Image          camera  (only with --camera)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.interfaces import (Qos, QosDurability, QosHistory, QosLiveliness,
                                QosReliability, QosTime)
from rosbags.rosbag2 import Writer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitti_to_rosbag2 import (TS, T, geodetic_to_enu, header, quat,  # noqa: E402
                              rot_to_quat, stamp, vec3)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
from nmea_gga_audit import parse as parse_nmea, read_lines  # noqa: E402

GPS_EPOCH, WEEK = 315964800, 604800
IMU, VELO, GNSS, SPAN, BASE, MAP, CAM = ("imu_link", "velo_link", "gnss_link", "span_link",
                                         "base_link", "map", "camera")


def se3(d: dict) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = np.array(d["R"], float)
    M[:3, 3] = np.array(d["t"], float)
    assert np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3), atol=1e-6), "R not orthonormal"
    return M


def tf_msg(ns: int, pairs):
    tfs = []
    for parent, child, M in pairs:
        tfs.append(T["geometry_msgs/msg/TransformStamped"](
            header=header(ns, parent), child_frame_id=child,
            transform=T["geometry_msgs/msg/Transform"](
                translation=vec3(*M[:3, 3]), rotation=quat(rot_to_quat(M[:3, :3])))))
    return T["tf2_msgs/msg/TFMessage"](transforms=tfs)


def ns_of(sec: float) -> int:
    return int(round(sec * 1e9))


def hdr_ns(h) -> int:
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_imu(m):
    ocov = np.zeros(9)
    ocov[0] = -1.0
    return T["sensor_msgs/msg/Imu"](
        header=header(hdr_ns(m.header), IMU),
        orientation=quat((0.0, 0.0, 0.0, 1.0)), orientation_covariance=ocov,
        angular_velocity=vec3(m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z),
        angular_velocity_covariance=np.zeros(9),
        linear_acceleration=vec3(m.linear_acceleration.x, m.linear_acceleration.y,
                                 m.linear_acceleration.z),
        linear_acceleration_covariance=np.zeros(9))


def make_cloud(m):
    PF = T["sensor_msgs/msg/PointField"]
    return T["sensor_msgs/msg/PointCloud2"](
        header=header(hdr_ns(m.header), VELO), height=m.height, width=m.width,
        fields=[PF(name=f.name, offset=f.offset, datatype=f.datatype, count=f.count) for f in m.fields],
        is_bigendian=m.is_bigendian, point_step=m.point_step, row_step=m.row_step,
        data=np.asarray(m.data, dtype=np.uint8), is_dense=m.is_dense)


def make_image(m):
    return T["sensor_msgs/msg/Image"](
        header=header(hdr_ns(m.header), CAM), height=m.height, width=m.width,
        encoding=m.encoding, is_bigendian=m.is_bigendian, step=m.step,
        data=np.asarray(m.data, dtype=np.uint8))


def make_fix(m, ns: int):
    St = T["sensor_msgs/msg/NavSatStatus"]
    return T["sensor_msgs/msg/NavSatFix"](
        header=header(ns, GNSS), status=St(status=m.status.status, service=m.status.service),
        latitude=m.latitude, longitude=m.longitude, altitude=m.altitude,
        position_covariance=np.asarray(m.position_covariance, float),
        position_covariance_type=m.position_covariance_type)


GGA_STATUS = {1: 0, 2: 1, 4: 2, 5: 2, 6: 0}   # GGA quality -> NavSatStatus (FIX, SBAS_FIX, GBAS_FIX)


def nmea_fixes(src: str, D: float, delay: float) -> list[tuple[int, int, object]]:
    """-> [(bag_ns, utc_ns, NavSatFix)] from GGA (+ GST sigma), time-ordered."""
    P = parse_nmea(read_lines(src))
    St = T["sensor_msgs/msg/NavSatStatus"]
    out = []
    for utc, lat, lon, q, _ns, _hdop, msl, N, _u in P["gga"]:
        if q not in GGA_STATUS or not all(map(math.isfinite, (lat, lon, msl, N))):
            continue
        cov = np.zeros(9)
        sg = P["gst"].get(round(utc, 2))
        if sg is not None and all(map(math.isfinite, sg)):
            cov[0], cov[4], cov[8] = sg[1] ** 2, sg[0] ** 2, sg[2] ** 2    # E (lon), N (lat), U
            ctype = 2                                                    # DIAGONAL_KNOWN
        else:
            ctype = 0                                                    # UNKNOWN
        ns = ns_of(utc + D)
        msg = T["sensor_msgs/msg/NavSatFix"](
            header=header(ns, GNSS), status=St(status=GGA_STATUS[q], service=1),
            latitude=lat, longitude=lon, altitude=msl + N,
            position_covariance=cov, position_covariance_type=ctype)
        out.append((ns + ns_of(delay), ns_of(utc), msg))
    out.sort(key=lambda x: x[0])
    return out


def make_timeref(ns: int, utc_ns: int, source: str):
    return T["sensor_msgs/msg/TimeReference"](header=header(ns, GNSS), time_ref=stamp(utc_ns),
                                              source=source)


def gt_attitude(roll_deg, pitch_deg, azimuth_deg) -> np.ndarray:
    """R_enu_body for the SPAN RFU body (NovAtel Z-X-Y)."""
    return (rot_z(-math.radians(azimuth_deg)) @ rot_x(math.radians(pitch_deg))
            @ rot_y(math.radians(roll_deg)))


def gt_row(m, gps_minus_utc: float, datum: str = "msl", vel: str = "enu"):
    h = m.header
    utc = GPS_EPOCH + h.gps_week * WEEK + h.gps_week_seconds / 1000.0 - gps_minus_utc
    und = float(m.undulation)  # geoid undulation N: ellipsoid height = MSL height + N
    if datum == "msl":
        alt_ell, alt_msl = m.altitude + und, m.altitude
    else:  # ellipsoid: MSL only known if the message carries N
        alt_ell, alt_msl = m.altitude, (m.altitude - und if und != 0.0 else float("nan"))
    R = gt_attitude(m.roll, m.pitch, m.azimuth)
    if vel == "body_forward":   # fields hold body (forward, right, up) -> RFU vector
        v_body = np.array([m.east_velocity, m.north_velocity, m.up_velocity], float)
        v_enu = R @ v_body
    else:
        v_enu = np.array([m.east_velocity, m.north_velocity, m.up_velocity], float)
        v_body = R.T @ v_enu
    return {"t_utc": utc, "lat": m.latitude, "lon": m.longitude,
            "alt_ell": alt_ell, "alt_msl": alt_msl, "undulation": und,
            "ve": float(v_enu[0]), "vn": float(v_enu[1]), "vu": float(v_enu[2]), "v_body": v_body,
            "roll_deg": m.roll, "pitch_deg": m.pitch, "azimuth_deg": m.azimuth,
            "lat_std": m.latitude_std, "lon_std": m.longitude_std, "alt_std": m.altitude_std,
            "roll_std_deg": m.roll_std, "pitch_std_deg": m.pitch_std, "azimuth_std_deg": m.azimuth_std,
            "ins_status": m.ins_status, "position_type": m.position_type,
            "extended_status": m.extended_status}


def make_gt_odom(ns: int, r: dict, enu: np.ndarray):
    R = gt_attitude(r["roll_deg"], r["pitch_deg"], r["azimuth_deg"])
    v_body = r["v_body"]
    pc = np.zeros(36)
    pc[0], pc[7], pc[14] = r["lon_std"] ** 2, r["lat_std"] ** 2, r["alt_std"] ** 2   # E, N, U
    pc[21], pc[28], pc[35] = (math.radians(r["pitch_std_deg"]) ** 2,                 # about x (right)
                              math.radians(r["roll_std_deg"]) ** 2,                  # about y (fwd)
                              math.radians(r["azimuth_std_deg"]) ** 2)
    P = T["geometry_msgs/msg/Pose"](
        position=T["geometry_msgs/msg/Point"](x=float(enu[0]), y=float(enu[1]), z=float(enu[2])),
        orientation=quat(rot_to_quat(R)))
    tw = T["geometry_msgs/msg/Twist"](linear=vec3(*v_body), angular=vec3(0, 0, 0))
    return T["nav_msgs/msg/Odometry"](
        header=header(ns, MAP), child_frame_id=SPAN,
        pose=T["geometry_msgs/msg/PoseWithCovariance"](pose=P, covariance=pc),
        twist=T["geometry_msgs/msg/TwistWithCovariance"](twist=tw, covariance=np.zeros(36)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nmea", help="NMEA log (file or archive.zip:member) when config has gnss.nmea")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--max-sec", type=float, default=0.0, help="convert only the first N s (test)")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    out = a.out.expanduser()
    if out.exists():
        sys.exit(f"{out} exists; remove it first")
    D = float(cfg["host_minus_utc_s"])
    L = float(cfg["gps_minus_utc_s"])
    datum = cfg.get("gt_altitude_datum")
    if datum not in ("msl", "ellipsoid"):
        sys.exit("config gt_altitude_datum must be 'msl' (20190428, 3.7.1) or 'ellipsoid' "
                 "(Medium-Urban-1, 4.6): what INSPVAX altitude is")
    vel = cfg.get("gt_fields", {}).get("north_velocity", "enu")
    if vel not in ("enu", "body_forward"):
        sys.exit(f"gt_fields.north_velocity: {vel!r} not supported (enu | body_forward)")
    tin = cfg["topics_in"]
    gcfg = cfg.get("gnss") or {}
    nmea = []
    if gcfg.get("nmea"):
        if not a.nmea:
            sys.exit(f"config wants GNSS from NMEA ({gcfg['nmea']}): pass --nmea")
        if not a.nmea.endswith(gcfg["nmea"]):
            sys.exit(f"--nmea {a.nmea} is not the configured {gcfg['nmea']}")
        nmea = nmea_fixes(a.nmea, D, float(gcfg.get("arrival_delay_s", 0.0)))
        print(f"NMEA: {len(nmea)} fixes from {gcfg['nmea']}")
    elif not tin.get("gnss"):
        sys.exit("no GNSS source: topics_in.gnss or gnss.nmea")
    ex = {k: se3(v) for k, v in cfg["extrinsics"].items()}

    qos_static = Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE,
                     QosDurability.TRANSIENT_LOCAL, QosTime(0, 0), QosTime(0, 0),
                     QosLiveliness.AUTOMATIC, QosTime(0, 0), False)
    wanted = {tin["imu"], tin["lidar"], tin["ground_truth"]} | ({tin["gnss"]} if tin.get("gnss") else set())
    if a.camera:
        if not tin.get("camera"):
            sys.exit("--camera: config has no topics_in.camera")
        wanted.add(tin["camera"])

    counts, gt_rows, origin = {}, [], None
    with AnyReader([a.bag.expanduser()]) as r, Writer(out, version=8) as w:
        c = {
            "imu": w.add_connection("/imu/data", "sensor_msgs/msg/Imu", typestore=TS),
            "lidar": w.add_connection("/lidar/points", "sensor_msgs/msg/PointCloud2", typestore=TS),
            "fix": w.add_connection("/gnss/fix", "sensor_msgs/msg/NavSatFix", typestore=TS),
            "tref": w.add_connection("/gnss/time_reference", "sensor_msgs/msg/TimeReference", typestore=TS),
            "gt": w.add_connection("/ground_truth/odom", "nav_msgs/msg/Odometry", typestore=TS),
            "tf": w.add_connection("/tf_static", "tf2_msgs/msg/TFMessage", typestore=TS,
                                   offered_qos_profiles=[qos_static]),
        }
        if a.camera:
            c["cam"] = w.add_connection("/camera/image", "sensor_msgs/msg/Image", typestore=TS)
        t_start = r.start_time
        tf = tf_msg(t_start, [(BASE, IMU, ex["base_link_T_imu_link"]),
                              (IMU, VELO, ex["imu_link_T_velo_link"]),
                              (IMU, GNSS, ex["imu_link_T_gnss_link"]),
                              (IMU, SPAN, ex["imu_link_T_span_link"])])
        w.write(c["tf"], t_start, TS.serialize_cdr(tf, tf.__msgtype__))

        def write(key, t, msg):
            w.write(c[key], t, TS.serialize_cdr(msg, msg.__msgtype__))
            counts[key] = counts.get(key, 0) + 1

        k_nmea = 0
        conns = [x for x in r.connections if x.topic in wanted]
        for conn, t_rec, raw in r.messages(connections=conns):
            if a.max_sec and (t_rec - t_start) / 1e9 > a.max_sec:
                break
            while k_nmea < len(nmea) and nmea[k_nmea][0] <= t_rec:   # keep bag time order
                tb, utc_ns, fx = nmea[k_nmea]
                if tb >= t_start:
                    write("fix", tb, fx)
                    write("tref", tb, make_timeref(fx.header.stamp.sec * 1_000_000_000
                                                   + fx.header.stamp.nanosec, utc_ns, "nmea_gga_utc"))
                k_nmea += 1
            m = r.deserialize(raw, conn.msgtype)
            topic = conn.topic
            if topic == tin["imu"]:
                outs = [("imu", make_imu(m))]
            elif topic == tin["lidar"]:
                outs = [("lidar", make_cloud(m))]
            elif topic == tin.get("camera"):
                outs = [("cam", make_image(m))]
            elif topic == tin.get("gnss"):
                utc_ns = hdr_ns(m.header)                   # receiver UTC epoch (3.2.1)
                ns = utc_ns + ns_of(D)
                outs = [("fix", make_fix(m, ns)), ("tref", make_timeref(ns, utc_ns, "ublox_utc"))]
            else:  # ground truth
                row = gt_row(m, L, datum, vel)
                row["t_host"] = row["t_utc"] + D
                if origin is None:
                    origin = (row["lat"], row["lon"], row["alt_ell"])
                enu = geodetic_to_enu(np.array(row["lat"]), np.array(row["lon"]), np.array(row["alt_ell"]),
                                      *origin)
                row["e"], row["n"], row["u"] = (float(x) for x in enu)
                gt_rows.append(row)
                outs = [("gt", make_gt_odom(ns_of(row["t_host"]), row, enu))]
            for key, msg in outs:
                write(key, t_rec, msg)

    csv_path = out / "ground_truth.csv"
    cols = ["t_host", "t_utc", "e", "n", "u", "lat", "lon", "alt_ell", "alt_msl", "undulation",
            "vn", "ve", "vu", "roll_deg",
            "pitch_deg", "azimuth_deg", "lat_std", "lon_std", "alt_std", "roll_std_deg",
            "pitch_std_deg", "azimuth_std_deg", "ins_status", "position_type", "extended_status"]
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for row in gt_rows:
            wr.writerow({k: row[k] for k in cols})
    print("written:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"map origin (lat, lon, ellipsoid height): {origin}")
    print(f"done: {out}  (+ {csv_path.name})")


if __name__ == "__main__":
    main()
