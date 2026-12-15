import numpy as np

from locpy.preprocess import LocalENU, imu_to_base

R_BI = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])   # RFU -> FLU


def test_imu_axes():
    # IMU x = vehicle right -> base -y ; IMU y = forward -> base +x ; z unchanged
    w, f = imu_to_base(R_BI, [0.1, 0.2, -0.0025], [0.22, 0.0, 9.79])
    np.testing.assert_allclose(w, [0.2, -0.1, -0.0025])
    np.testing.assert_allclose(f, [0.0, -0.22, 9.79])
    W, F = imu_to_base(R_BI, np.zeros((5, 3)), np.tile([0, 0, 9.8], (5, 1)))
    assert F.shape == (5, 3) and np.allclose(F[:, 2], 9.8)


def test_enu_small_offsets():
    enu = LocalENU(22.3, 114.17, 5.0)          # Hong Kong
    np.testing.assert_allclose(enu.to_enu(22.3, 114.17, 5.0), [0, 0, 0], atol=1e-6)
    d = enu.to_enu(22.3 + 1e-5, 114.17, 5.0)   # ~1.107 m north
    assert abs(d[1] - 1.107) < 0.01 and abs(d[0]) < 1e-6
    d = enu.to_enu(22.3, 114.17 + 1e-5, 5.0)   # 1.113 * cos(22.3 deg) ~ 1.030 m east
    assert abs(d[0] - 1.030) < 0.01
    assert abs(enu.to_enu(22.3, 114.17, 15.0)[2] - 10.0) < 1e-6
