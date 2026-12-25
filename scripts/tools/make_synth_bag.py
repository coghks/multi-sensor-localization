#!/usr/bin/env python3
"""Synthetic bag in the converter's output format, to test the ROS 2 node without UrbanNav.

Same drive as the Localizer golden test (make_golden.parked_then_turn: parked 15 s with
GNSS jumps, then a turn; one GNSS outlier, a 0.7 s IMU gap). Writes what
scripts/convert/urbannav_to_rosbag2.py writes:
  /imu/data (imu_link RFU), /gnss/fix (NavSatFix, gnss_link, ENU covariance),
  /ground_truth/odom (map -> span_link, twist in span_link), /tf_static (transient local),
  ground_truth.csv, plus config.yaml (extrinsics with a lever arm, eskf.static_acc_std).
Record (= playback) time: IMU on time, GNSS +0.15 s, GT +0.6 s (like 20190428).

  python scripts/tools/make_synth_bag.py --out /tmp/synth_bag
  python scripts/tools/eskf_offline.py /tmp/synth_bag /tmp/synth_bag/config.yaml ... --csv a.csv
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/convert"))
sys.path.insert(0, str(ROOT / "scripts/tools"))
from kitti_to_rosbag2 import TS, T, header, quat, rot_to_quat, vec3  # noqa: E402
from locpy import eskf, synth  # noqa: E402
from locpy.frames import FrameGraph  # noqa: E402
from locpy.preprocess import geodetic_to_ecef  # noqa: E402
from make_golden import parked_then_turn  # noqa: E402
from rosbags.interfaces import (Qos, QosDurability, QosHistory, QosLiveliness,  # noqa: E402
                                QosReliability, QosTime)
from rosbags.rosbag2 import Writer  # noqa: E402

ORIGIN = (22.30, 114.18, 10.0)
CONFIG = {
    "extrinsics": {
        "base_link_T_imu_link": {"R": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], "t": [0, 0, 0]},
        "imu_link_T_gnss_link": {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0.1, 0.4, 1.1]},
        "imu_link_T_span_link": {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]},
    },
    "eskf": {"static_acc_std": 0.3},   # synthetic accel noise is 0.2 m/s^2 per sample
}


def enu_to_geodetic(p, lat0, lon0, h0):
    la, lo = np.radians(lat0), np.radians(lon0)
    R = np.array([[-np.sin(lo), np.cos(lo), 0],
                  [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                  [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])
    x, y, z = geodetic_to_ecef(lat0, lon0, h0) + R.T @ p
    a, e2 = 6378137.0, 6.69437999014e-3
    lon = np.arctan2(y, x)
    r = np.hypot(x, y)
    lat = np.arctan2(z, r * (1 - e2))
    for _ in range(10):
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        h = r / np.cos(lat) - N
        lat = np.arctan2(z, r * (1 - e2 * N / (N + h)))
    N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.degrees(lat), np.degrees(lon), r / np.cos(lat) - N


def span_rpy(R):
    """Inverse of offline.span_attitude (NovAtel Z-X-Y, RFU body)."""
    p = np.arcsin(R[2, 1])
    psi = np.arctan2(-R[0, 1], R[1, 1])
    r = np.arctan2(-R[2, 0], R[2, 2])
    return np.degrees(r), np.degrees(p), -np.degrees(psi)


def ns(t):
    return int(round(t * 1e9))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--T", type=float, default=45.0)
    a = ap.parse_args()

    fg = FrameGraph.from_config(CONFIG)
    R_bi = fg.lookup("base_link", "imu_link")[:3, :3]
    lever = fg.lookup("base_link", "gnss_link")[:3, 3]
    R_bs = fg.lookup("base_link", "span_link")[:3, :3]
    noise = eskf.NoiseParams()
    tr = parked_then_turn(a.T, t_go=15.0)
    sd = synth.make_sensors(tr, noise, [0.03, -0.02, 0.05], [0.001, -0.002, 0.003],
                            gnss_sigma=1.5, lever_arm=lever, seed=7)
    rng = np.random.default_rng(3)
    t0 = 1.7e9
    gnss_t = tr.t[sd.gnss_idx] + 0.0033
    gnss = sd.gnss.copy()
    jump = gnss_t < 12
    gnss[jump] += rng.normal(0, 20, (jump.sum(), 3)) * [1, 1, 0]
    gnss[np.argmin(np.abs(gnss_t - 35.0))] += [40.0, -25.0, 0]
    keep = ~((tr.t > 28.0) & (tr.t < 28.7))

    if a.out.exists():
        shutil.rmtree(a.out)
    msgs = []   # (record ns, connection key, msg)
    for i in np.flatnonzero(keep):
        w_i, f_i = R_bi.T @ sd.w_m[i], R_bi.T @ sd.f_m[i]
        ocov = np.zeros(9)
        ocov[0] = -1.0
        m = T["sensor_msgs/msg/Imu"](
            header=header(ns(t0 + tr.t[i]), "imu_link"),
            orientation=quat((0.0, 0.0, 0.0, 1.0)), orientation_covariance=ocov,
            angular_velocity=vec3(*w_i), angular_velocity_covariance=np.zeros(9),
            linear_acceleration=vec3(*f_i), linear_acceleration_covariance=np.zeros(9))
        msgs.append((ns(t0 + tr.t[i]), "imu", m))
    St = T["sensor_msgs/msg/NavSatStatus"]
    for t, p in zip(gnss_t, gnss):
        lat, lon, h = enu_to_geodetic(p, *ORIGIN)
        cov = np.zeros(9)
        cov[0], cov[4], cov[8] = 1.0, 1.0, 4.0
        m = T["sensor_msgs/msg/NavSatFix"](
            header=header(ns(t0 + t), "gnss_link"), status=St(status=0, service=1),
            latitude=float(lat), longitude=float(lon), altitude=float(h),
            position_covariance=cov, position_covariance_type=2)
        msgs.append((ns(t0 + t + 0.15), "fix", m))
    rows = []
    for i in range(0, len(tr.t), 10):
        R_es = tr.R[i] @ R_bs
        r, p, az = span_rpy(R_es)
        lat, lon, h = enu_to_geodetic(tr.p[i], *ORIGIN)
        rows.append(dict(t_host=repr(float(t0 + tr.t[i])), lat=repr(float(lat)), lon=repr(float(lon)),
                         alt_ell=repr(float(h)), e=repr(float(tr.p[i, 0])), n=repr(float(tr.p[i, 1])),
                         u=repr(float(tr.p[i, 2])), ve=repr(float(tr.v[i, 0])), vn=repr(float(tr.v[i, 1])),
                         vu=repr(float(tr.v[i, 2])), roll_deg=repr(float(r)), pitch_deg=repr(float(p)),
                         azimuth_deg=repr(float(az))))
        v_s = R_es.T @ tr.v[i]
        m = T["nav_msgs/msg/Odometry"](
            header=header(ns(t0 + tr.t[i]), "map"), child_frame_id="span_link",
            pose=T["geometry_msgs/msg/PoseWithCovariance"](
                pose=T["geometry_msgs/msg/Pose"](
                    position=T["geometry_msgs/msg/Point"](x=float(tr.p[i, 0]), y=float(tr.p[i, 1]),
                                                          z=float(tr.p[i, 2])),
                    orientation=quat(rot_to_quat(R_es))), covariance=np.zeros(36)),
            twist=T["geometry_msgs/msg/TwistWithCovariance"](
                twist=T["geometry_msgs/msg/Twist"](linear=vec3(*v_s), angular=vec3(0, 0, 0)),
                covariance=np.zeros(36)))
        msgs.append((ns(t0 + tr.t[i] + 0.6), "gt", m))
    msgs.sort(key=lambda x: x[0])

    qos_static = Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE,
                     QosDurability.TRANSIENT_LOCAL, QosTime(0, 0), QosTime(0, 0),
                     QosLiveliness.AUTOMATIC, QosTime(0, 0), False)
    with Writer(a.out, version=8) as w:
        c = {"imu": w.add_connection("/imu/data", "sensor_msgs/msg/Imu", typestore=TS),
             "fix": w.add_connection("/gnss/fix", "sensor_msgs/msg/NavSatFix", typestore=TS),
             "gt": w.add_connection("/ground_truth/odom", "nav_msgs/msg/Odometry", typestore=TS),
             "tf": w.add_connection("/tf_static", "tf2_msgs/msg/TFMessage", typestore=TS,
                                    offered_qos_profiles=[qos_static])}
        tfs = []
        for key in CONFIG["extrinsics"]:
            parent, _, child = key.partition("_T_")
            M = fg.lookup(parent, child)
            tfs.append(T["geometry_msgs/msg/TransformStamped"](
                header=header(msgs[0][0], parent), child_frame_id=child,
                transform=T["geometry_msgs/msg/Transform"](
                    translation=vec3(*M[:3, 3]), rotation=quat(rot_to_quat(M[:3, :3])))))
        tf = T["tf2_msgs/msg/TFMessage"](transforms=tfs)
        w.write(c["tf"], msgs[0][0], TS.serialize_cdr(tf, tf.__msgtype__))
        for t, k, m in msgs:
            w.write(c[k], t, TS.serialize_cdr(m, m.__msgtype__))
    with open(a.out / "ground_truth.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (a.out / "config.yaml").write_text(yaml.safe_dump(CONFIG, sort_keys=False))
    print(f"wrote {a.out}: {keep.sum()} IMU, {len(gnss_t)} fixes, {len(rows)} GT, "
          f"{a.T:.0f} s, lever {lever}")


if __name__ == "__main__":
    main()
