"""B4: injected faults, with and without the handling in offline.run (weeks 11-12 S7)."""
from dataclasses import replace

import numpy as np
import pytest

from locpy import faults, offline
from test_eskf_lidar import lidar
from test_eskf_offline import converted_inputs


@pytest.fixture(scope="module")
def data():
    inp = converted_inputs("straight", T=110.0, seed=4)
    return inp, lidar(inp)


def run(inp, lo, on):
    o = offline.Options(gnss_scale=5.0, nhc_sigma=0.2, zupt_sigma=0.2, static_acc_std_thr=0.02,
                        **(faults.B4 if on else {}))
    r = offline.run(inp, o, lo)
    ev = offline.evaluate(inp, r)
    return r, np.hypot(ev["d"][:, 0], ev["d"][:, 1]), ev["t"] - inp.gt_t[0]


def test_no_fault_handling_changes_nothing(data):
    a, b = run(*data, False)[0], run(*data, True)[0]
    assert np.array_equal(a["p"], b["p"])
    assert (b["mode"][50:] == 0).all()


def test_gnss_offset_is_rejected(data):
    inp, lo = data
    bad = faults.gnss_offset(inp, 50, 70)
    _, off, _ = run(bad, lo, False)
    r, on, _ = run(bad, lo, True)
    assert off.max() > 8 and on.max() < 2, (off.max(), on.max())
    assert (~r["gnss_used"]).sum() == 19                       # and accepted again afterwards


def test_gnss_returning_from_a_slow_error_is_used(data):
    """20190428, 440-470 s: GNSS drifts off over 30 s, pulls the filter along, then jumps back to
    the truth. The jump must not be taken for a fault."""
    inp, lo = data
    t = inp.gnss_t - inp.gt_t[0]
    ramp = np.where((t > 50) & (t < 80), (t - 50) / 30, 0.0)[:, None]
    bad = replace(inp, gnss_p=inp.gnss_p + ramp * [15.0, -15.0, 0.0])
    r, on, _ = run(bad, lo, True)
    _, off, _ = run(bad, lo, False)
    assert np.hypot(*r["gnss_y"][(r["gnss_t"] - inp.gt_t[0] > 70) & (r["gnss_t"] - inp.gt_t[0] < 80), :2].T).max() > 8
    back = r["gnss_t"] - inp.gt_t[0] >= 80
    assert r["gnss_used"][back].all()
    assert on[-1] < off[-1] + 0.5


def test_reported_slip_is_ignored(data):
    inp, lo = data
    t0 = inp.gt_t[0]
    out = faults.gnss_drop(inp, 40, 80)
    _, off, _ = run(out, faults.lidar_slip(lo, t0, 45, 75), False)
    _, on, _ = run(out, faults.lidar_slip(lo, t0, 45, 75), True)
    assert off.max() > 15 and on.max() < 0.3 * off.max(), (off.max(), on.max())


def test_silent_slip_recovers_with_gnss(data):
    """Nothing tells that the LiDAR is wrong, so the error in the outage stays. What the handling
    must do is let GNSS remove it. Large errors trip the NIS gate and re-acquire anyway (straight);
    a few metres do not, and without the raised uncertainty they decay slowly (circle)."""
    inp, lo = data
    t0 = inp.gt_t[0]
    _, on, _ = run(faults.gnss_drop(inp, 40, 80), faults.lidar_slip(lo, t0, 45, 75, flagged=False), True)
    assert on.max() > 15 and on[-1] < 3
    inp = converted_inputs("circle", T=150.0, seed=4)
    out, bad = faults.gnss_drop(inp, 60, 120), faults.lidar_slip(lidar(inp), t0, 70, 100, flagged=False)
    off, on = run(out, bad, False)[1], run(out, bad, True)[1]
    assert off[-1] > 2 and on[-1] < 0.5 * off[-1], (off[-1], on[-1])


def test_both_lost_modes_and_smooth_output(data):
    inp, lo = data
    t0 = inp.gt_t[0]
    r, e, _ = run(faults.gnss_drop(inp, 40, 80), faults.lidar_drop(lo, t0, 45, 75), True)
    t = r["t"] - t0
    name = lambda x: offline.MODES[r["mode"][np.searchsorted(t, x)]]              # noqa: E731
    assert [name(x) for x in (30, 44.5, 60, 78, 100)] == ["GNSS + LiDAR", "LiDAR only", "dead reckoning",
                                                          "LiDAR only", "GNSS + LiDAR"]
    q = offline.smooth_output(r["t"], r["p"], r["v"])
    dv = np.diff(q, axis=0) - 0.5 * (r["v"][1:] + r["v"][:-1]) * np.diff(r["t"])[:, None]
    off = np.linalg.norm(q - r["p"], axis=1)
    assert np.all(np.linalg.norm(dv, axis=1) <= np.maximum(0.1, off[:-1] / 10 * 0.1 + 0.1 * np.linalg.norm(
        np.diff(r["p"], axis=0), axis=1)) + 0.2)
    assert e[-1] < 4
