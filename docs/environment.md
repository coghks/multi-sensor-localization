# 개발 환경 구축 기록

## 기본

- Ubuntu 22.04 LTS, ROS 2 Humble (`ros-humble-desktop`, `ros-dev-tools`)
- `git cmake build-essential libeigen3-dev`
- 설치 검증: talker/listener, `ros2 bag record/play`, RViz2 TF (계획서 11쪽)

## 추가 apt 패키지

```bash
sudo apt install \
  ros-humble-pcl-ros ros-humble-pcl-conversions \
  ros-humble-tf2-eigen ros-humble-tf2-geometry-msgs \
  ros-humble-robot-localization \
  libgeographic-dev \
  libgtest-dev python3-pytest \
  python3-venv python3-pip
```

| 패키지 | 용도 |
|---|---|
| pcl_ros / pcl_conversions | PointCloud2 ↔ PCL |
| tf2_eigen | TF ↔ `Eigen::Isometry3d` |
| robot_localization | B0 기준선 비교용 EKF |
| GeographicLib | WGS84 → ENU 변환 검증 |

## Python venv

```bash
python3 -m venv ~/venvs/loc --system-site-packages
source ~/venvs/loc/bin/activate
pip install "numpy<2" pykitti rosbags evo matplotlib pandas scipy
touch ~/venvs/loc/COLCON_IGNORE
```

- Humble은 시스템 numpy 1.21 기준 빌드 → `numpy<2` 고정 (venv에는 1.26.4 설치됨, 1.x ABI 호환)
- `--system-site-packages`로 rclpy 등 ROS 패키지 접근 유지

## colcon과 venv

`colcon`, `ros2` CLI는 shebang이 `/usr/bin/python3`이라 venv를 무시한다. venv 패키지를 쓰는 `ament_python` 노드는 venv Python으로 빌드한다.

```bash
source /opt/ros/humble/setup.bash
source ~/venvs/loc/bin/activate
cd ~/loc_ws && python -m colcon build --symlink-install
```

## 나중에 설치

| 시점 | 항목 |
|---|---|
| 9~10주 | Open3D, small_gicp 또는 fast_gicp (비교용) |
| 13~14주 | Genesis (Windows 데스크톱, `rosbags`로 bag 녹화 → Ubuntu에서 재생) |
| 심화 | GTSAM, RTKLIB(`rnx2rtkp`) |
| 15~16주 | Docker, CI |
