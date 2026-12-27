"""B0: robot_localization ekf_node (GNSS position + raw IMU) on a converted UrbanNav bag.

  ros2 launch loc_eskf b0.launch.py bag:=$B config:=$C csv:=/tmp/b0_2019.csv
  ros2 bag play $B --clock -p --topics /imu/data /gnss/fix /tf_static     (SPACE)
  python scripts/tools/traj_compare.py $B $C /tmp/b1_2019.csv /tmp/b0_2019.csv /tmp/b0_2019_plain.csv

Two ekf_nodes on the same playback: b0_ekf (GNSS + IMU + NHC pseudo-measurement) -> csv,
b0_ekf_plain (GNSS + IMU only) -> csv with _plain.

Needs: sudo apt install ros-humble-robot-localization
Initial state = first ground_truth.csv row (B1 also starts from GT). b0_adapter feeds
ekf_node the same ENU origin, GNSS sigma floors and IMU noise as B1 (config/eskf.yaml or
the sigma_* launch args) and writes ekf_node's /odometry at 10 Hz to csv.
"""
import csv
import math
import os

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def nodes(context):
    arg = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    bag = os.path.expanduser(arg("bag"))
    with open(os.path.join(bag, "ground_truth.csv")) as f:
        row = next(csv.DictReader(f))
    cfg = yaml.safe_load(open(os.path.expanduser(arg("config"))))
    ex = cfg["extrinsics"]
    R_bi = np.array(ex["base_link_T_imu_link"]["R"], float)
    R_is = np.array(ex["imu_link_T_span_link"]["R"], float)
    R_sb = (R_bi @ R_is).T
    # SPAN RFU attitude, NovAtel Z-X-Y (offline.span_attitude), then base_link
    R = rot("z", -math.radians(float(row["azimuth_deg"]))) @ rot("x", math.radians(float(row["pitch_deg"]))) \
        @ rot("y", math.radians(float(row["roll_deg"]))) @ R_sb
    yaw, pitch, roll = math.atan2(R[1, 0], R[0, 0]), -math.asin(R[2, 0]), math.atan2(R[2, 1], R[2, 2])
    vb = R.T @ np.array([float(row["ve"]), float(row["vn"]), float(row["vu"])])
    x0 = [float(row["e"]), float(row["n"]), float(row["u"]), roll, pitch, yaw, *vb] + [0.0] * 6

    eskf = yaml.safe_load(open(os.path.join(get_package_share_directory("loc_eskf"), "config",
                                            "eskf.yaml")))["loc_eskf"]["ros__parameters"]
    ad = {"use_sim_time": True, "origin_lat": float(row["lat"]), "origin_lon": float(row["lon"]),
          "origin_alt": float(row["alt_ell"]), "csv_path": os.path.expanduser(arg("csv")),
          "sigma_h_min": float(arg("sigma_h_min") or eskf["sigma_h_min"]),
          "sigma_v_min": float(arg("sigma_v_min") or eskf["sigma_v_min"]),
          "acc_n": eskf["acc_n"], "gyr_n": eskf["gyr_n"],
          "imu_rate_hz": float((cfg.get("eskf") or {}).get("imu_rate_hz", 100)),
          "nhc_sigma": eskf["nhc_sigma"], "nhc_hz": eskf["nhc_hz"]}
    out = os.path.expanduser(arg("csv"))
    if out:
        ad["csv_path_plain"] = out[:-4] + "_plain.csv" if out.endswith(".csv") else out + "_plain"
    ekf_cfg = os.path.join(get_package_share_directory("loc_eskf"), "config", "b0_ekf.yaml")
    common = yaml.safe_load(open(ekf_cfg))["b0_ekf"]["ros__parameters"]
    plain = {k: v for k, v in common.items() if not k.startswith("twist0")}
    return [
        Node(package="loc_eskf", executable="b0_adapter", name="b0_adapter", output="screen",
             parameters=[ad], remappings=[("b0/odom", "/b0/odom")]),
        # B0 = GNSS + IMU + NHC (/b0/odom, csv); B0-plain = GNSS + IMU (/b0/odom_plain)
        Node(package="robot_localization", executable="ekf_node", name="b0_ekf", output="screen",
             parameters=[common, {"use_sim_time": True, "initial_state": x0}],
             remappings=[("odometry/filtered", "/b0/odom")]),
        Node(package="robot_localization", executable="ekf_node", name="b0_ekf_plain",
             output="screen", parameters=[plain, {"use_sim_time": True, "initial_state": x0}],
             remappings=[("odometry/filtered", "/b0/odom_plain")]),
    ]


def generate_launch_description():
    args = [DeclareLaunchArgument("bag"), DeclareLaunchArgument("config"),
            DeclareLaunchArgument("csv", default_value=""),
            DeclareLaunchArgument("sigma_h_min", default_value=""),
            DeclareLaunchArgument("sigma_v_min", default_value="")]
    return LaunchDescription(args + [OpaqueFunction(function=nodes)])
