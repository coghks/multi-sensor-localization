"""The C++ golden files must match what the current Python code produces, and the
synthetic bag for the ROS 2 node must load in the offline runner."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_golden_csvs_are_up_to_date(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts/tools/make_golden.py"), "--out-dir",
                    str(tmp_path)], check=True, capture_output=True)
    for name in ("golden.csv", "localizer.csv", "golden_clone.csv", "localizer_lidar.csv"):
        committed = ROOT / "ros2/loc_eskf/test/golden" / name
        assert (tmp_path / name).read_text() == committed.read_text(), \
            f"Python changed: run scripts/tools/make_golden.py and commit {name}"


def test_synth_bag_runs_offline(tmp_path):
    pytest.importorskip("rosbags")
    out = tmp_path / "bag"
    subprocess.run([sys.executable, str(ROOT / "scripts/tools/make_synth_bag.py"), "--out",
                    str(out)], check=True, capture_output=True)
    csv = tmp_path / "py.csv"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/tools/eskf_offline.py"), str(out),
                        str(out / "config.yaml"), "--nhc", "0.2", "--zupt", "0.2",
                        "--sigma-v-min", "50", "--csv", str(csv)],
                       check=True, capture_output=True, text=True)
    assert "GNSS used 31 / rejected 13 (re-acquired 1)" in r.stdout   # = ROS node (2026-12-25)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/tools/traj_compare.py"), str(out),
                        str(out / "config.yaml"), str(csv), str(csv)],
                       check=True, capture_output=True, text=True)
    assert "|dp| max 0.00e+00" in r.stdout
