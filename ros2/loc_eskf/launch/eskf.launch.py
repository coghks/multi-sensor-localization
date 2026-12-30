"""B1: loc_eskf node on a converted UrbanNav bag.

  ros2 launch loc_eskf eskf.launch.py bag:=~/data/bags/urbannav_20190428 \\
      config:=config/urbannav_20190428.yaml csv:=/tmp/b1.csv
  ros2 bag play ~/data/bags/urbannav_20190428 --clock -p \
      --topics /imu/data /gnss/fix /ground_truth/odom /tf_static      (other terminal)
  -> wait ~2 s, press SPACE in the play terminal (or
     ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume)

Start paused: the player's publishers need ~1 s of DDS discovery, and messages sent
before that are lost (bag play -d did not help in tests). If the node misses the first
GT message it warns: the start then differs from eskf_offline.py.

lidar:=true adds the LiDAR odometry node and fuses it (B4, config/eskf_lidar.yaml); play
/lidar/points too. lo_csv:=<file> writes its trajectory in the lidar_odom.py format.
lidar:=external fuses a /lidar/odom that something else publishes.

origin_{lat,lon,alt} = first row of <bag>/ground_truth.csv (same map origin as the
converter's /ground_truth/odom and the offline runner); static_acc_std_thr from the
dataset config (eskf.static_acc_std). Any node parameter can be overridden with
params:=<yaml> after config/eskf.yaml.
"""
import csv
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def node(context):
    arg = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    bag = os.path.expanduser(arg("bag"))
    with open(os.path.join(bag, "ground_truth.csv")) as f:
        row = next(csv.DictReader(f))
    params = {"use_sim_time": True, "origin_lat": float(row["lat"]),
              "origin_lon": float(row["lon"]), "origin_alt": float(row["alt_ell"]),
              "gt_t0": float(row["t_host"]),
              "csv_path": os.path.expanduser(arg("csv"))}
    lo = {"use_sim_time": True, "gt_t0": params["gt_t0"], "csv_path": os.path.expanduser(arg("lo_csv"))}
    if arg("config"):
        cfg = yaml.safe_load(open(os.path.expanduser(arg("config"))))
        thr = (cfg.get("eskf") or {}).get("static_acc_std")
        if thr is not None:
            params["static_acc_std_thr"] = float(thr)
        hz = (cfg.get("eskf") or {}).get("imu_rate_hz")
        if hz is not None:
            params["static_window"] = int(round(float(hz)))   # 1 s window
        for k in ("lidar_stamp", "lidar_time_offset_s", "lidar_elev_correction_deg", "lidar_imu_yaw_deg"):
            if k in cfg:
                lo[k] = str(cfg[k]) if k == "lidar_stamp" else float(cfg[k])
    files = [os.path.join(get_package_share_directory("loc_eskf"), "config", "eskf.yaml")]
    lidar = arg("lidar").lower()
    if lidar not in ("true", "false", "external"):
        raise ValueError("lidar:=true, false or external")
    if lidar != "false":
        files.append(os.path.join(get_package_share_directory("loc_eskf"), "config", "eskf_lidar.yaml"))
    if arg("params"):
        files.append(os.path.expanduser(arg("params")))
    for k in ("sigma_h_min", "sigma_v_min", "static_acc_std_thr", "nhc_sigma", "zupt_sigma"):
        if arg(k):
            params[k] = float(arg(k))
    nodes = [Node(package="loc_eskf", executable="eskf_node", name="loc_eskf", output="screen",
                 parameters=files + [params], remappings=[("odom", "/eskf/odom"),
                                                          ("odom_lagged", "/eskf/odom_lagged")])]
    if lidar == "true":
        nodes.append(Node(package="loc_eskf", executable="lidar_odom_node", name="lidar_odom",
                          output="screen", parameters=[lo]))
    return nodes


def generate_launch_description():
    args = [DeclareLaunchArgument("bag"), DeclareLaunchArgument("config", default_value=""),
            DeclareLaunchArgument("csv", default_value=""),
            DeclareLaunchArgument("lidar", default_value="false"),
            DeclareLaunchArgument("lo_csv", default_value=""),
            DeclareLaunchArgument("params", default_value="")]
    args += [DeclareLaunchArgument(k, default_value="") for k in
             ("sigma_h_min", "sigma_v_min", "static_acc_std_thr", "nhc_sigma", "zupt_sigma")]
    return LaunchDescription(args + [OpaqueFunction(function=node)])
