#!/usr/bin/env bash
# B4 online: C++ LiDAR odometry + fusion nodes on a converted bag in real time, then compare with
# the Python run and ground truth.
#
#   scripts/tools/b4_node.sh BAG CONFIG OUT_PREFIX [PYTHON_LO.csv]
#
# Needs a sourced workspace with loc_eskf built. Writes OUT_PREFIX.txt (send this), .png,
# _lo.csv, _b4.csv, .log. PYTHON_LO.csv = lidar_odom.py --csv of the same bag. RATE=1 (default) is
# the real-time test.
set -eo pipefail
[ $# -ge 3 ] || { sed -n 2,11p "$0"; exit 1; }
BAG=$(realpath "$1"); CFG=$(realpath "$2"); OUT=$(realpath -m "$3"); PYLO=${4:+$(realpath "$4")}
TOOLS=$(dirname "$(realpath "$0")")
command -v ros2 > /dev/null || { echo "ros2 not found: source the workspace first"; exit 1; }
ros2 pkg executables loc_eskf | grep -q lidar_odom_node || { echo "lidar_odom_node missing: colcon build --packages-select loc_eskf, then source install/setup.bash"; exit 1; }

set -m    # own process group for the launch, so that ctrl-c reaches the nodes and they print their summary
rm -f "$OUT"_lo.csv "$OUT"_b4.csv
ros2 launch loc_eskf eskf.launch.py bag:="$BAG" config:="$CFG" csv:="$OUT"_b4.csv lidar:=true \
    lo_csv:="$OUT"_lo.csv > "$OUT.log" 2>&1 &
L=$!
trap 'kill -INT -$L 2> /dev/null || true' EXIT
sleep 4
kill -0 $L 2> /dev/null || { cat "$OUT.log"; exit 1; }
( sleep 4; ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume > /dev/null ) &
echo "playing $BAG in real time ..."
ros2 bag play "$BAG" --clock -p -r "${RATE:-1}" --topics /imu/data /gnss/fix /ground_truth/odom \
    /tf_static /lidar/points > "$OUT.play.log" 2>&1
sleep 3
kill -INT -$L; wait $L || true
trap - EXIT

{
  echo "== nodes"
  grep -E "WARN|ERROR|died|used|IMU received|[0-9] scans,|processing|->" "$OUT.log" \
    | grep -v "ms/scan (max" | sed 's/\[INFO\] \[[0-9.]*\] //'
  if [ -n "$PYLO" ]; then
    echo; echo "== LiDAR odometry: Python, node"
    python "$TOOLS/traj_compare.py" "$BAG" "$CFG" "$PYLO" "$OUT"_lo.csv
    echo; echo "== fusion: Python, node"
    python "$TOOLS/eskf_offline.py" "$BAG" "$CFG" --sigma-v-min 50 --nhc 0.2 --zupt 0.2 --nhc-yaw -1.5 \
        --gnss-scale 5 --b4 --lidar-odom "$PYLO" --csv "$OUT"_py.csv | grep -E "used|horizontal"
    python "$TOOLS/traj_compare.py" "$BAG" "$CFG" "$OUT"_py.csv "$OUT"_b4.csv --plot "$OUT.png"
  else
    echo; echo "== fusion"
    python "$TOOLS/traj_compare.py" "$BAG" "$CFG" "$OUT"_b4.csv --plot "$OUT.png"
  fi
} 2>&1 | tee "$OUT.txt"
