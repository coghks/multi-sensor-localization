"""Weeks 9-10 S2a: PointCloud2 reading and point-time / seam analysis on synthetic scans."""
import numpy as np
import pytest

from locpy.lidar import cloud, synth, timing

POSE = (np.eye(3), np.array([20.0, 0, 2.0]))


def scan(**kw):
    return synth.scan(synth.street(), synth.static_pose(*POSE), **kw)


@pytest.mark.parametrize("cov,az0,spin", [(365, 30, -1), (360, 30, -1), (357, -120, 1)])
def test_rotation_and_seam(cov, az0, spin):
    s = scan(az0=np.deg2rad(az0), spin=spin, coverage_deg=cov)
    r = timing.rotation_from_time(s.xyz, s.ring, s.t)
    assert r.rate == pytest.approx(spin * 2 * np.pi / 0.1, rel=1e-6)
    assert np.rad2deg(r.az_start) == pytest.approx(az0, abs=0.01)
    z = timing.seam_from_density(s.xyz, s.ring)
    assert z.res_deg == pytest.approx(0.2, abs=1e-6)
    assert z.coverage_deg == pytest.approx(cov, abs=0.5)
    if cov > 360:                                   # band between the end and the start azimuth
        assert z.overlap_deg == pytest.approx(cov - 360, abs=1.01)
        assert z.center_deg == pytest.approx(az0 + spin * (cov - 360) / 2, abs=1.0)
    else:
        assert z.overlap_deg == 0
    if cov < 360:
        assert z.gap_deg == pytest.approx(360 - cov, abs=1.01)


def test_point_times_from_azimuth():
    s = scan(az0=np.deg2rad(77), spin=-1)
    t = timing.point_times(s.xyz, 0.1, -1, np.deg2rad(77))
    assert np.max(np.abs(t - s.t)) < 1e-9


# --------------------------------------------------------------- PointCloud2 round trip

def _typestore():
    from rosbags.typesys import Stores, get_typestore
    return get_typestore(Stores.ROS2_HUMBLE)


def make_msg(TS, s, stamp, with_time):
    """Velodyne-driver-like layout: x y z (pad) intensity ring [time], point_step 32."""
    T = TS.types
    PF = T["sensor_msgs/msg/PointField"]
    fields = [PF(name="x", offset=0, datatype=7, count=1), PF(name="y", offset=4, datatype=7, count=1),
              PF(name="z", offset=8, datatype=7, count=1),
              PF(name="intensity", offset=16, datatype=7, count=1),
              PF(name="ring", offset=20, datatype=4, count=1)]
    if with_time:
        fields.append(PF(name="time", offset=24, datatype=7, count=1))
    dt = cloud.cloud_dtype(fields, 32)
    a = np.zeros(len(s.xyz) + 1, dt)
    a["x"][:-1], a["y"][:-1], a["z"][:-1] = s.xyz.T
    a["x"][-1] = np.nan                              # a no-return point must be dropped
    a["ring"][:-1] = s.ring
    if with_time:
        a["time"][:-1] = s.t
    sec = int(stamp)
    hdr = T["std_msgs/msg/Header"](stamp=T["builtin_interfaces/msg/Time"](
        sec=sec, nanosec=int(round((stamp - sec) * 1e9))), frame_id="velo_link")
    return T["sensor_msgs/msg/PointCloud2"](
        header=hdr, height=1, width=len(a), fields=fields, is_bigendian=False, point_step=32,
        row_step=32 * len(a), data=np.frombuffer(a.tobytes(), np.uint8), is_dense=False)


@pytest.mark.parametrize("with_time", [True, False])
def test_bag_round_trip(tmp_path, with_time):
    from rosbags.rosbag2 import Writer
    TS = _typestore()
    scans = [scan(seed=k) for k in range(3)]
    out = tmp_path / "bag"
    with Writer(out, version=8) as w:
        c = w.add_connection("/lidar/points", "sensor_msgs/msg/PointCloud2", typestore=TS)
        for k, s in enumerate(scans):
            m = make_msg(TS, s, 100.0 + 0.1 * k, with_time)
            w.write(c, int((100.1 + 0.1 * k) * 1e9), TS.serialize_cdr(m, m.__msgtype__))
    got = list(cloud.iter_scans(out))
    assert len(got) == 3
    g, s = got[1], scans[1]
    assert g.stamp == pytest.approx(100.1, abs=1e-9)
    assert g.n_raw == len(s.xyz) + 1
    np.testing.assert_allclose(g.xyz, s.xyz, atol=1e-5)          # float32 in the message
    np.testing.assert_array_equal(g.ring, s.ring)
    assert (g.time is not None) == with_time
    assert len(list(cloud.iter_scans(out, every=2))) == 2
    assert len(list(cloud.iter_scans(out, t0=100.05, t1=100.15))) == 1


def test_times_from_file_order():
    s = scan(az0=np.deg2rad(40), spin=-1, coverage_deg=361)    # synth = firing order
    t = timing.times_from_order(s.xyz, -2 * np.pi / 0.1)
    assert np.max(np.abs(t - (s.t - s.t[0]))) < 1e-9
