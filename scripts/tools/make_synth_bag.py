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
from locpy import so3  # noqa: E402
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


def lidar_msgs(a, tr, fg, t0, base_height=1.72):
    """Ray-cast HDL-32E scans along the truth (plaza scene around the 25 m circle)."""
    from locpy import so3
    from locpy.lidar import cloud, synth as lsynth

    T_bv = fg.lookup("base_link", "velo_link")
    center = 25.0 * np.array([-np.sin(0.7), np.cos(0.7)])     # parked_then_turn: r 25, psi0 0.7
    scene = lsynth.shifted(lsynth.plaza(r_free=33.0, extent=95.0), center)

    def pose(t):
        k = int(np.clip(np.searchsorted(tr.t, t) - 1, 0, len(tr.t) - 2))
        u = (t - tr.t[k]) / (tr.t[k + 1] - tr.t[k])
        R = tr.R[k] @ so3.exp(u * so3.log(tr.R[k].T @ tr.R[k + 1]))
        p = (1 - u) * tr.p[k] + u * tr.p[k + 1] + [0, 0, base_height]
        return R @ T_bv[:3, :3], p + R @ T_bv[:3, 3]

    out = []
    starts = np.arange(a.lidar_window[0], a.lidar_window[1], 0.1)
    for k, ts in enumerate(starts):
        s = lsynth.scan(scene, pose, t0=ts, az0=np.deg2rad(60 - 0.45 * k), spin=-1, seed=k)
        if a.lidar == "mu1":
            stamp, tf = ts, s.t - ts
        else:
            stamp, tf = s.t.max(), None
        m = cloud.to_msg(T, s.xyz, s.ring, t0 + stamp + a.lidar_offset, tf)
        out.append((ns(t0 + s.t.max() + 0.025), "lidar", m))
        if k % 20 == 0:
            print(f"  lidar {k + 1}/{len(starts)}")
    return out


def lidar_odom_msgs(tr, t0):
    """/lidar/odom as the LiDAR odometry node publishes it, simulated: true motion + noise in its own
    world, one lost direction (20-22 s), one failed scan (24 s), a gap (31-35 s). Also as CSV rows."""
    rng = np.random.default_rng(9)
    gi = np.arange(3, len(tr.t), 10)
    p, R, msgs, rows = np.zeros(3), so3.exp(np.array([0.0, 0.0, 1.0])), [], []
    for k, i in enumerate(gi):
        if k:
            j = gi[k - 1]
            p = p + R @ (tr.R[j].T @ (tr.p[i] - tr.p[j]) + rng.normal(0, 0.005, 3))
            R = R @ tr.R[j].T @ tr.R[i] @ so3.exp(rng.normal(0, 2e-4, 3))
        t = tr.t[i]
        if 31 < t < 35:
            continue
        ratio = 0.003 if 20 < t < 22 else 0.2
        ok = not 23.95 < t < 24.05
        h = header(ns(t0 + t + 0.0021), "lidar_odom")
        u = tr.R[i][:, 0]                                    # weak along the road
        C = 1e-6 * (np.eye(3) + (1 / ratio - 1) * np.outer(R @ tr.R[i].T @ u, R @ tr.R[i].T @ u))
        cov = np.zeros((6, 6))
        cov[:3, :3] = C
        if not ok:
            cov[0, 0] = -1.0
        q = so3.R_to_quat(R)
        msgs.append((ns(t0 + t + 0.18), "lo", T["nav_msgs/msg/Odometry"](
            header=h, child_frame_id="base_link",
            pose=T["geometry_msgs/msg/PoseWithCovariance"](
                pose=T["geometry_msgs/msg/Pose"](
                    position=T["geometry_msgs/msg/Point"](x=float(p[0]), y=float(p[1]), z=float(p[2])),
                    orientation=quat(q)), covariance=cov.ravel()),
            twist=T["geometry_msgs/msg/TwistWithCovariance"](
                twist=T["geometry_msgs/msg/Twist"](linear=vec3(0, 0, 0), angular=vec3(0, 0, 0)),
                covariance=np.zeros(36)))))
        rows.append([h.stamp.sec + h.stamp.nanosec * 1e-9, *p, 0.0, ratio, *q, int(not ok)])
    return msgs, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--T", type=float, default=45.0)
    ap.add_argument("--lidar", choices=["mu1", "2019"],
                    help="add /lidar/points: mu1 = stamp at scan start + time field, "
                         "2019 = stamp at scan end, no time field (S2b)")
    ap.add_argument("--lidar-window", type=float, nargs=2, default=(17.0, 27.0),
                    help="scan start times [s] (ray casting is ~1 s per scan)")
    ap.add_argument("--lidar-offset", type=float, default=0.0,
                    help="error added to every LiDAR stamp [s], to test offset estimation")
    ap.add_argument("--lidar-odom", action="store_true",
                    help="add a simulated /lidar/odom and lo.csv (S8b, tests the fusion node alone)")
    a = ap.parse_args()

    if a.lidar:
        CONFIG["extrinsics"]["imu_link_T_velo_link"] = {   # 2019-like: Rz(-90), 0.28 m above
            "R": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], "t": [0, 0, 0.28]}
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
    if a.lidar:
        msgs += lidar_msgs(a, tr, fg, t0)
    if a.lidar_odom:
        lo_msgs, lo_rows = lidar_odom_msgs(tr, t0)
        msgs += lo_msgs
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
        if a.lidar:
            c["lidar"] = w.add_connection("/lidar/points", "sensor_msgs/msg/PointCloud2", typestore=TS)
        if a.lidar_odom:
            c["lo"] = w.add_connection("/lidar/odom", "nav_msgs/msg/Odometry", typestore=TS)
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
    if a.lidar_odom:
        with open(a.out / "lo.csv", "w") as f:
            f.write("t_host,e,n,u,yaw_deg,eig_ratio,qx,qy,qz,qw,fallback\n")
            f.writelines(",".join(repr(float(v)) for v in r) + "\n" for r in lo_rows)
    (a.out / "config.yaml").write_text(yaml.safe_dump(CONFIG, sort_keys=False))
    print(f"wrote {a.out}: {keep.sum()} IMU, {len(gnss_t)} fixes, {len(rows)} GT, "
          f"{a.T:.0f} s, lever {lever}")


if __name__ == "__main__":
    main()
