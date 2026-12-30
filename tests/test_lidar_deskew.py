"""Weeks 9-10 S2b: motion compensation on synthetic scans taken while turning."""
from types import SimpleNamespace

import numpy as np
import pytest

from locpy.lidar import deskew, icp, synth

V, WZ = 10.0, 0.5            # 10 m/s, 0.5 rad/s yaw: 1 m and 2.9 deg per revolution


def pose(t):
    yaw = WZ * t
    return synth.rpy(0, 0, yaw), np.array([20 + V / WZ * np.sin(yaw), V / WZ * (1 - np.cos(yaw)), 2.0])


@pytest.fixture(scope="module")
def moving():
    sc = synth.street()
    s = synth.scan(sc, pose, t0=0.0, az0=np.deg2rad(50), spin=-1, range_noise=0.0)
    return sc, s


def motion(s, t_ref, v=(V, 0, 0), gyro_rate=100.0):
    gt = np.arange(-0.05, 0.2, 1 / gyro_rate)
    return deskew.Motion(t_ref, s.t.min(), s.t.max(), gt, np.tile([0, 0, WZ], (len(gt), 1)), v)


def in_ref_frame(s, t_ref):
    Rs = np.array([pose(t)[0] for t in s.t])
    ts = np.array([pose(t)[1] for t in s.t])
    world = np.einsum("nij,nj->ni", Rs, s.xyz) + ts
    Rr, tr = pose(t_ref)
    return (world - tr) @ Rr


@pytest.mark.parametrize("t_ref", [0.0, 0.05, 0.1])
def test_exact_motion_removes_distortion(moving, t_ref):
    _, s = moving
    truth = in_ref_frame(s, t_ref)
    raw = np.linalg.norm(s.xyz - truth, axis=1).max()
    fixed = np.linalg.norm(deskew.deskew(s.xyz, s.t, motion(s, t_ref)) - truth, axis=1).max()
    assert raw > 1.0
    assert fixed < 1e-4


def test_icp_with_and_without_deskew(moving):
    sc, s = moving
    t_ref = 0.1
    ref = synth.scan(sc, synth.static_pose(*pose(t_ref)), seed=5)     # distortion-free map
    tg = icp.Target.build(icp.voxel_downsample(ref.xyz, 0.5))
    errs = {}
    for name, pts in (("raw", s.xyz), ("deskew", deskew.deskew(s.xyz, s.t, motion(s, t_ref)))):
        r = icp.register(tg, icp.voxel_downsample(pts, 0.5))
        dp, dth = icp.pose_error(r.R, r.t, np.eye(3), np.zeros(3))
        errs[name] = (np.linalg.norm(dp), np.linalg.norm(dth))
    assert errs["raw"][0] > 0.2                      # ~half the 1 m motion
    assert errs["deskew"][0] < 0.02
    assert errs["deskew"][1] < 0.05 * np.pi / 180


def test_scan_times_from_field_and_order():
    s = synth.scan(synth.street(), synth.static_pose(*pose(0.0)), az0=0.3, spin=-1)
    rel = s.t - s.t[0]
    with_field = SimpleNamespace(stamp=100.0, time=rel, xyz=s.xyz)
    np.testing.assert_allclose(deskew.scan_times(with_field, "start"), 100.0 + rel)
    no_field = SimpleNamespace(stamp=100.0, time=None, xyz=s.xyz)
    t_end = deskew.scan_times(no_field, "end", rate=-2 * np.pi / 0.1)
    assert t_end[-1] == pytest.approx(100.0)
    np.testing.assert_allclose(t_end - t_end[0], rel, atol=1e-9)
