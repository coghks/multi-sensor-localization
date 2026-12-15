"""FrameGraph against both UrbanNav configs and the user's tf2_echo output (2026-12-15)."""
from pathlib import Path

import numpy as np
import pytest

from locpy.frames import FrameGraph, rpy_deg, se3, se3_inv

CFG = Path(__file__).resolve().parents[1] / "config"


def Rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_mu1_matches_tf2_echo():
    g = FrameGraph.from_config(CFG / "urbannav_mu1.yaml")
    bTv = g.lookup("base_link", "velo_link")
    np.testing.assert_allclose(bTv[:3, :3], Rz(-90), atol=1e-12)
    np.testing.assert_allclose(bTv[:3, 3], [0, 0, 0.28], atol=1e-12)
    bTg = g.lookup("base_link", "gnss_link")
    np.testing.assert_allclose(bTg[:3, 3], [0.86, 0, -0.31], atol=1e-12)  # 0.86 m forward
    np.testing.assert_allclose(rpy_deg(bTg[:3, :3]), [0, 0, -90], atol=1e-9)


def test_20190428_lidar_x_points_backward():
    g = FrameGraph.from_config(CFG / "urbannav_20190428.yaml")
    bTv = g.lookup("base_link", "velo_link")
    np.testing.assert_allclose(bTv[:3, :3], Rz(180), atol=1e-12)
    np.testing.assert_allclose(bTv[:3, :3] @ [1, 0, 0], [-1, 0, 0], atol=1e-12)


def test_sibling_lookup_and_inverse():
    g = FrameGraph.from_config(CFG / "urbannav_mu1.yaml")
    vTg = g.lookup("velo_link", "gnss_link")
    # antenna in LiDAR frame: imu-frame offset minus LiDAR offset (both R = I to imu)
    np.testing.assert_allclose(vTg[:3, 3], [0, 0.86, -0.59], atol=1e-12)
    np.testing.assert_allclose(g.lookup("gnss_link", "velo_link"), se3_inv(vTg), atol=1e-12)
    np.testing.assert_allclose(g.lookup("imu_link", "imu_link"), np.eye(4))


def test_errors():
    g = FrameGraph()
    g.add("a", "b", np.eye(4))
    g.add("x", "y", np.eye(4))
    with pytest.raises(KeyError):
        g.lookup("a", "nope")
    with pytest.raises(KeyError):
        g.lookup("a", "y")          # two trees
    with pytest.raises(ValueError):
        g.add("c", "b", np.eye(4))  # second parent
    with pytest.raises(ValueError):
        g.add("b", "a", np.eye(4))  # cycle
    with pytest.raises(ValueError):
        se3(np.diag([1, 1, -1]), [0, 0, 0])  # reflection
