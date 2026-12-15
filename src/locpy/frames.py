"""Static frame tree (tf2-like) for sensor extrinsics.

Convention (same as config/*.yaml and tf2): a_T_b maps points in frame b to frame a,
x_a = R x_b + t. lookup(target, source) returns target_T_source, the same argument
order as tf2 lookupTransform(target_frame, source_frame) and `tf2_echo target source`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml


def se3(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float)
    T[:3, 3] = np.asarray(t, float)
    if not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6):
        raise ValueError("R is not orthonormal")
    if np.linalg.det(T[:3, :3]) < 0:
        raise ValueError("R is a reflection (det -1)")
    return T


def se3_inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


class FrameGraph:
    """Tree of static transforms: every frame has at most one parent (as in tf2)."""

    def __init__(self) -> None:
        self._parent: dict[str, tuple[str, np.ndarray]] = {}  # child -> (parent, parent_T_child)
        self._frames: set[str] = set()

    @property
    def frames(self) -> set[str]:
        return set(self._frames)

    def add(self, parent: str, child: str, parent_T_child: np.ndarray) -> None:
        if parent == child:
            raise ValueError(f"self loop: {child}")
        if child in self._parent and self._parent[child][0] != parent:
            raise ValueError(f"{child} already has parent {self._parent[child][0]}")
        if child in self._chain(parent):
            raise ValueError(f"cycle: {child} is an ancestor of {parent}")
        self._parent[child] = (parent, np.asarray(parent_T_child, float))
        self._frames |= {parent, child}

    def _chain(self, frame: str) -> list[str]:
        """frame, its parent, ..., root."""
        out = [frame]
        while out[-1] in self._parent:
            out.append(self._parent[out[-1]][0])
        return out

    def _root_T(self, frame: str) -> tuple[str, np.ndarray]:
        T = np.eye(4)
        f = frame
        while f in self._parent:
            p, pTf = self._parent[f]
            T = pTf @ T
            f = p
        return f, T

    def lookup(self, target: str, source: str) -> np.ndarray:
        """target_T_source (x_target = T x_source)."""
        for f in (target, source):
            if f not in self._frames:
                raise KeyError(f"unknown frame: {f}")
        r1, root_T_target = self._root_T(target)
        r2, root_T_source = self._root_T(source)
        if r1 != r2:
            raise KeyError(f"{target} and {source} are not connected ({r1} vs {r2})")
        return se3_inv(root_T_target) @ root_T_source

    def edges(self):
        for child, (parent, T) in sorted(self._parent.items()):
            yield parent, child, T

    @classmethod
    def from_config(cls, path_or_dict) -> "FrameGraph":
        cfg = path_or_dict
        if not isinstance(cfg, dict):
            cfg = yaml.safe_load(Path(path_or_dict).read_text())
        g = cls()
        for key, val in cfg["extrinsics"].items():
            parent, sep, child = key.partition("_T_")
            if not sep or not parent or not child:
                raise ValueError(f"extrinsic key must be <parent>_T_<child>: {key}")
            g.add(parent, child, se3(val["R"], val["t"]))
        return g


def rpy_deg(R: np.ndarray) -> np.ndarray:
    """Fixed-axis roll/pitch/yaw (R = Rz(yaw) Ry(pitch) Rx(roll)), degrees; as tf2_echo prints."""
    pitch = np.arcsin(-np.clip(R[2, 0], -1, 1))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.degrees([roll, pitch, yaw])
