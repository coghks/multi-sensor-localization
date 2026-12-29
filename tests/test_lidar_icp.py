"""Weeks 9-10 S1: synthetic LiDAR + point-to-plane ICP.

Scans are ray cast on exact geometry, so a registration error comes only from range
noise and sampling. Tolerances are set from the S1 runs (docs/lidar.md, S1 section).
"""
import numpy as np
import pytest

from locpy import so3
from locpy.lidar import icp, synth

H = np.array([0.0, 0.0, 2.0])
DEG = np.pi / 180
POSE_A = (np.eye(3), np.array([20.0, 0, 0]) + H)
POSE_B = (synth.rpy(0.008, -0.006, 3 * DEG), np.array([21.0, 0.3, 0]) + H)


def relative(a, b):
    """T_A_B from two sensor -> world poses."""
    (Ra, ta), (Rb, tb) = a, b
    return Ra.T @ Rb, Ra.T @ (tb - ta)


def pair(scene, seed=0, noise=0.02):
    A = synth.scan(scene, synth.static_pose(*POSE_A), seed=seed + 1, range_noise=noise)
    B = synth.scan(scene, synth.static_pose(*POSE_B), seed=seed + 2, range_noise=noise)
    tg = icp.Target.build(icp.voxel_downsample(A.xyz, 0.5))
    return icp.register(tg, icp.voxel_downsample(B.xyz, 0.5))


@pytest.fixture(scope="module")
def street():
    return synth.street()


def test_scan_shape_and_fields(street):
    s = synth.scan(street, synth.static_pose(*POSE_A))
    assert 40_000 < len(s.xyz) < 57_600          # 32 x 1800 rays, sky misses
    assert set(np.unique(s.ring)) <= set(range(32))
    assert np.all((s.t >= 0) & (s.t < 0.1))
    world = s.xyz @ POSE_A[0].T + POSE_A[1]
    assert world[:, 2].min() > -0.1                # nothing below the ground (noise 2 cm)


def test_voxel_point_mode_keeps_measured_points():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 5, (2000, 3))
    out = icp.voxel_downsample(xyz, 1.0)
    assert len(out) == len(np.unique(np.floor(xyz), axis=0))
    assert all((xyz == p).all(axis=1).any() for p in out[:50])


def test_jacobian_matches_finite_difference():
    rng = np.random.default_rng(1)
    R, t = so3.exp(rng.normal(0, 0.3, 3)), rng.normal(0, 1, 3)
    p, n, c = rng.normal(0, 5, 3), rng.normal(0, 1, 3), rng.normal(0, 1, 3)
    n /= np.linalg.norm(n)

    def r(dx):
        return n @ (R @ so3.exp(dx[3:]) @ p + t + dx[:3] - c)

    J_an = np.r_[n, np.cross(p, n @ R)]
    eps = 1e-6
    J_num = np.array([(r(eps * e) - r(-eps * e)) / (2 * eps) for e in np.eye(6)])
    np.testing.assert_allclose(J_an, J_num, atol=1e-7)


def test_recovers_known_transform(street):
    res = pair(street)
    dp, dth = icp.pose_error(res.R, res.t, *relative(POSE_A, POSE_B))
    assert res.converged
    assert np.linalg.norm(dp) < 0.01
    assert np.linalg.norm(dth) < 0.05 * DEG


def test_corridor_is_flagged_degenerate(street):
    good = pair(street)
    bad = pair(synth.corridor())
    ratio = lambda r: r.info_t_eig[0] / r.info_t_eig[-1]   # noqa: E731
    assert ratio(good) > 0.1
    assert ratio(bad) < 0.01
    assert abs(bad.info_t_vec[0, 0]) > 0.99           # weak direction = along the corridor (x)
    dp, _ = icp.pose_error(bad.R, bad.t, *relative(POSE_A, POSE_B))
    assert abs(dp[0]) > 0.3                           # and it really is not recovered


def test_straight_scan_to_scan_drift(street):
    poses = [(np.eye(3), np.array([20.0 + k, 0, 0]) + H) for k in range(12)]
    scans = [synth.scan(street, synth.static_pose(*p), seed=k) for k, p in enumerate(poses)]
    Rw, tw = poses[0]
    Rv, tv = np.eye(3), np.zeros(3)
    tg = icp.Target.build(icp.voxel_downsample(scans[0].xyz, 0.5))
    for s in scans[1:]:
        res = icp.register(tg, icp.voxel_downsample(s.xyz, 0.5), Rv, tv)  # constant velocity guess
        Rv, tv = res.R, res.t
        tw, Rw = tw + Rw @ res.t, Rw @ res.R
        tg = icp.Target.build(icp.voxel_downsample(s.xyz, 0.5))
    dp, dth = icp.pose_error(Rw, tw, *poses[-1])
    assert np.linalg.norm(dp) < 0.011 * 0.5           # < 0.05 % of 11 m (S1 run: 0.018 %)
    assert np.linalg.norm(dth) < 0.1 * DEG
