#!/usr/bin/env python3
"""Compare a converted bag's /tf_static with the FrameGraph built from its config.

    python scripts/tools/check_tf_static.py ~/data/bags/urbannav_mu1 config/urbannav_mu1.yaml

Prints every edge in the bag, then base_link -> each sensor (translation, RPY deg)
and the max difference against the config. Exit 1 on a mismatch.
"""
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy.frames import FrameGraph, rpy_deg, se3  # noqa: E402


def quat_to_R(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main(bag: str, cfg: str, tol: float = 1e-6) -> int:
    from_bag = FrameGraph()
    n_msgs = 0
    with AnyReader([Path(bag).expanduser()]) as r:
        conns = [c for c in r.connections if c.topic == "/tf_static"]
        for c, _, raw in r.messages(connections=conns):
            n_msgs += 1
            for tf in r.deserialize(raw, c.msgtype).transforms:
                q, t = tf.transform.rotation, tf.transform.translation
                from_bag.add(tf.header.frame_id, tf.child_frame_id,
                             se3(quat_to_R(q.x, q.y, q.z, q.w), [t.x, t.y, t.z]))
    from_cfg = FrameGraph.from_config(cfg)
    print(f"/tf_static messages: {n_msgs}")
    for p, c, _ in from_bag.edges():
        print(f"  edge {p} -> {c}")
    worst = 0.0
    root = "base_link"
    for f in sorted(from_cfg.frames - {root}):
        Tb, Tc = from_bag.lookup(root, f), from_cfg.lookup(root, f)
        d = float(np.abs(Tb - Tc).max())
        worst = max(worst, d)
        print(f"  {root} <- {f:10s} t={np.round(Tb[:3, 3], 3)} rpy_deg={np.round(rpy_deg(Tb[:3, :3]), 2)}"
              f"  |bag-config|max={d:.1e}")
    print("OK" if worst < tol else f"MISMATCH (max {worst:.3e})")
    return 0 if worst < tol else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
