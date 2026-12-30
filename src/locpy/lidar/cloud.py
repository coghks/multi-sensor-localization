"""PointCloud2 -> numpy, and scans read straight from a converted rosbag2 (weeks 9-10, S2).

No cache: a PointCloud2 payload is a plain byte buffer, np.frombuffer with a structured
dtype built from msg.fields is zero-copy, so reading the bag again is mostly disk I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

# sensor_msgs/PointField datatype -> numpy
_PF = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


@dataclass
class RawScan:
    stamp: float                 # header.stamp [s]
    xyz: np.ndarray              # (N, 3) float64, sensor frame, finite only
    ring: np.ndarray | None      # (N,) int
    time: np.ndarray | None      # (N,) per-point time field [s] (relative to stamp), if present
    intensity: np.ndarray | None
    n_raw: int                   # width * height before dropping NaN
    fields: tuple                # field names, for the audit


def cloud_dtype(fields, point_step: int, bigendian: bool = False) -> np.dtype:
    e = ">" if bigendian else "<"
    names, formats, offsets = [], [], []
    for f in fields:
        names.append(f.name)
        fmt = e + _PF[f.datatype]
        formats.append(fmt if f.count <= 1 else (fmt, f.count))
        offsets.append(f.offset)
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})


def to_array(msg) -> np.ndarray:
    dt = cloud_dtype(msg.fields, msg.point_step, bool(msg.is_bigendian))
    n = msg.width * msg.height
    buf = np.ascontiguousarray(np.asarray(msg.data, dtype=np.uint8))
    if msg.height > 1 and msg.row_step != msg.width * msg.point_step:      # padded rows
        buf = np.ascontiguousarray(
            buf.reshape(msg.height, msg.row_step)[:, : msg.width * msg.point_step]).ravel()
    return np.frombuffer(buf, dtype=dt, count=n)


def to_scan(msg, stamp: float) -> RawScan:
    a = to_array(msg)
    names = a.dtype.names
    xyz = np.stack([a["x"], a["y"], a["z"]], -1).astype(float)
    ok = np.all(np.isfinite(xyz), axis=1) & np.any(xyz != 0, axis=1)
    get = lambda k: a[k][ok].astype(float) if k in names else None      # noqa: E731
    ring = a["ring"][ok].astype(int) if "ring" in names else None
    return RawScan(stamp=stamp, xyz=xyz[ok], ring=ring, time=get("time"),
                   intensity=get("intensity"), n_raw=len(a), fields=names)


def iter_scans(bag_dir, topic: str = "/lidar/points", t0: float | None = None,
               t1: float | None = None, every: int = 1) -> Iterator[RawScan]:
    """Scans in bag order. t0/t1 filter on header.stamp (absolute seconds)."""
    from rosbags.highlevel import AnyReader

    with AnyReader([Path(bag_dir).expanduser()]) as r:
        conns = [c for c in r.connections if c.topic == topic]
        if not conns:
            raise SystemExit(f"{topic} not in {bag_dir}: {[c.topic for c in r.connections]}")
        k = -1
        # bag (receive) time is stamp + 14..125 ms in both sequences: pre-filter on it so
        # messages outside [t0, t1] are not deserialised
        kw = {}
        if t0 is not None:
            kw["start"] = int((t0 - 1.0) * 1e9)
        if t1 is not None:
            kw["stop"] = int((t1 + 1.0) * 1e9)
        for c, _, raw in r.messages(connections=conns, **kw):
            m = r.deserialize(raw, c.msgtype)
            st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if (t0 is not None and st < t0) or (t1 is not None and st > t1):
                continue
            k += 1
            if k % every:
                continue
            yield to_scan(m, st)


def crop(xyz_s: np.ndarray, T_b_s: np.ndarray, r_min: float = 2.0, r_max: float = 80.0,
         box=(2.5, 1.2)) -> tuple[np.ndarray, np.ndarray]:
    """Range gate in the sensor frame, then drop the ego-vehicle box in base_link.
    Returns (points in base_link, kept mask)."""
    r = np.linalg.norm(xyz_s, axis=1)
    b = xyz_s @ T_b_s[:3, :3].T + T_b_s[:3, 3]
    keep = (r > r_min) & (r < r_max) & ~((np.abs(b[:, 0]) < box[0]) & (np.abs(b[:, 1]) < box[1]))
    return b[keep], keep


def correct_elevation(xyz_s: np.ndarray, deg: float) -> np.ndarray:
    """Add `deg` to every point's elevation angle in the sensor frame (range, azimuth kept).

    Not a mounting pitch: a pitch lifts the front and lowers the back, this lifts all
    directions (a cone). A calibration error of this kind makes flat ground look like a
    bowl, and scan-to-map odometry then bends the map: 0.1 deg -> 0.5 deg of pitch per
    100 m on the synthetic street (S3).
    """
    if deg == 0:
        return xyz_s
    a = np.deg2rad(deg)
    h = np.maximum(np.hypot(xyz_s[:, 0], xyz_s[:, 1]), 1e-9)
    h2 = h * np.cos(a) - xyz_s[:, 2] * np.sin(a)
    z2 = h * np.sin(a) + xyz_s[:, 2] * np.cos(a)
    return np.c_[xyz_s[:, :2] * (h2 / h)[:, None], z2]


def to_msg(types, xyz: np.ndarray, ring: np.ndarray, stamp: float, time: np.ndarray | None = None,
           frame_id: str = "velo_link"):
    """Velodyne-driver-like PointCloud2 (x y z pad intensity ring [time], point_step 32).
    `types` = a rosbags typestore's .types. For synthetic bags and tests."""
    PF = types["sensor_msgs/msg/PointField"]
    fields = [PF(name="x", offset=0, datatype=7, count=1), PF(name="y", offset=4, datatype=7, count=1),
              PF(name="z", offset=8, datatype=7, count=1),
              PF(name="intensity", offset=16, datatype=7, count=1),
              PF(name="ring", offset=20, datatype=4, count=1)]
    if time is not None:
        fields.append(PF(name="time", offset=24, datatype=7, count=1))
    a = np.zeros(len(xyz), cloud_dtype(fields, 32))
    a["x"], a["y"], a["z"] = np.asarray(xyz).T
    a["ring"] = ring
    if time is not None:
        a["time"] = time
    sec = int(np.floor(stamp))
    hdr = types["std_msgs/msg/Header"](stamp=types["builtin_interfaces/msg/Time"](
        sec=sec, nanosec=int(round((stamp - sec) * 1e9)) % 1_000_000_000), frame_id=frame_id)
    return types["sensor_msgs/msg/PointCloud2"](
        header=hdr, height=1, width=len(a), fields=fields, is_bigendian=False, point_step=32,
        row_step=32 * len(a), data=np.frombuffer(a.tobytes(), np.uint8), is_dense=True)
