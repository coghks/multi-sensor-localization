"""The C++ golden file must match what the current Python ESKF produces."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_golden_csv_is_up_to_date(tmp_path):
    out = tmp_path / "golden.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/tools/make_golden.py"), "--out", str(out)],
                   check=True, capture_output=True)
    committed = ROOT / "ros2/loc_eskf/test/golden/golden.csv"
    assert out.read_text() == committed.read_text(), \
        "Python ESKF changed: run scripts/tools/make_golden.py and commit golden.csv"
