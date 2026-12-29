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
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if (t0 is not None and st < t0) or (t1 is not None and st > t1):
                continue
            k += 1
            if k % every:
                continue
            yield to_scan(m, st)
