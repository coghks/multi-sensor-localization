"""Regression: OXTS idx 1035-1069 stamp pattern of 2011_09_26_drive_0005_extract (report 2.2.1)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "audit"))
from kitti_ts_audit import nonadjacent_dups  # noqa: E402

STEPS = ([*range(0, 6)] + [*range(0, 6)] + [6] + [*range(1, 7)] + [*range(7, 13)]
         + [19, 20, 21, 16, 17, 18, 19, 20, 21, 22])


def test_oxts_resend_pattern():
    t = np.array(STEPS, dtype=np.int64) * 10_000_000  # 10 ms steps
    pairs = nonadjacent_dups(t)
    assert len(pairs) == 20
    assert {j for _, j in pairs} == {*range(6, 12), *range(13, 19), 31, 32, 33}  # 15 rows (1041-46, 1048-53, 1066-68)
    assert (0, 6) in pairs and (1, 13) in pairs  # 1035~1041, 1036~1048


def test_adjacent_dup_not_counted():
    t = np.array([0, 0, 1, 2], dtype=np.int64) * 10_000_000
    assert nonadjacent_dups(t) == []
