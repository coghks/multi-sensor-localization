#!/usr/bin/env python3
"""Weeks 11-12 S7 (B4): B3 under injected faults, without and with the fault handling.

  python scripts/tools/b4_faults.py BAG CONFIG lo.csv --plot b4.png                  # GNSS outage of the bag
  python scripts/tools/b4_faults.py BAG CONFIG lo.csv --outage 340 440 --plot b4.png

Scenarios, all with the GNSS outage g0-g1; w = the 30 s of the outage with the longest path:
  no fault          B3 as in S6
  LiDAR drop        no scans for 60 s, g0-80 to g0-20, GNSS available
  both lost         no scans in w: IMU + NHC only
  slip, reported    LiDAR sees 80 % of the motion in w and the ICP reports the weak direction
  slip, silent      the same, not reported
  GNSS +28 m        fixes shifted by 28 m for 20 s, g0-50 to g0-30, covariance unchanged
Handling (faults.B4): direction without information ignored, GNSS jumps rejected while LiDAR is
healthy, uncertainty raised when LiDAR and filter disagree. "step" is the largest correction in the
filter position, "smooth" the largest one after offline.smooth_output (rest hidden, max 1 m/s).
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from locpy import faults, offline  # noqa: E402

D = 180 / np.pi
_inp = _lo = None


def _load(bag, cfg, csv):
    global _inp, _lo
    _inp, _lo = offline.load_bag(bag, cfg), offline.load_lidar_odom(csv, cfg)


def _windows(outage):
    """GNSS outage and its fastest 30 s, s after first GT."""
    t0 = _inp.gt_t[0]
    if outage is None:
        g = _inp.gnss_t[(_inp.gnss_t >= t0) & (_inp.gnss_t <= _inp.gt_t[-1])] - t0
        i = int(np.argmax(np.diff(g)))
        outage = (g[i], g[i + 1])
    sp = np.hypot(_inp.gt_v[:, 0], _inp.gt_v[:, 1])
    s = np.arange(outage[0] + 5, outage[1] - 35, 1.0)
    path = [np.interp(np.arange(a, a + 30), _inp.gt_t - t0, sp).sum() for a in s]
    a = float(s[int(np.argmax(path))])
    return tuple(outage), (a, a + 30.0)


def _run(job):
    name, on, o, outage = job
    (g0, g1), w = _windows(outage)
    t0 = _inp.gt_t[0]
    inp = _inp if outage is None else faults.gnss_drop(_inp, g0, g1)
    lo = _lo
    win = w
    if name == "LiDAR drop":
        win = (g0 - 80, g0 - 20)
        lo = faults.lidar_drop(lo, t0, *win)
    elif name == "both lost":
        lo = faults.lidar_drop(lo, t0, *w)
    elif name.startswith("slip"):
        lo = faults.lidar_slip(lo, t0, *w, flagged="reported" in name)
    elif name.startswith("GNSS"):
        win = (g0 - 50, g0 - 30)
        inp = faults.gnss_offset(inp, *win)
    start = max(0.0, g0 - 150)
    end = min(inp.gt_t[-1] - t0, g1 + 60)
    r = offline.run(inp, replace(o, start=start, duration=end - start, **(faults.B4 if on else {})), lo)
    q = offline.smooth_output(r["t"], r["p"], r["v"])
    ev, es = offline.evaluate(inp, r), offline.evaluate(inp, {**r, "p": q})
    step = lambda x: float(np.max(np.linalg.norm((np.diff(x, axis=0) - 0.5 * (r["v"][1:] + r["v"][:-1])      # noqa: E731
                                                  * np.diff(r["t"])[:, None])[:, :2], axis=1)))
    return dict(t=ev["t"] - t0, e=np.hypot(ev["d"][:, 0], ev["d"][:, 1]), es=np.hypot(es["d"][:, 0], es["d"][:, 1]),
                in3=ev["h_in3sig"], step=step(r["p"]), sstep=step(q), lo_rej=int((~r["lo_used"]).sum()),
                g_rej=int((~r["gnss_used"]).sum()), mode_t=r["t"] - t0, mode=r["mode"], win=win, gap=(g0, g1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("config")
    ap.add_argument("lo")
    ap.add_argument("--nhc-yaw", type=float, default=-1.5)
    ap.add_argument("--gnss-scale", type=float, default=5.0)
    ap.add_argument("--outage", type=float, nargs=2, metavar=("A", "B"))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    o = offline.Options(sigma_v_min=50, nhc_sigma=0.2, zupt_sigma=0.2, nhc_yaw=a.nhc_yaw / D, gnss_scale=a.gnss_scale,
                        static_acc_std_thr=float(cfg.get("eskf", {}).get("static_acc_std", 0.08)))
    names = ["no fault", "LiDAR drop", "both lost", "slip, reported", "slip, silent", "GNSS +28 m"]
    jobs = [(n, on, o, tuple(a.outage) if a.outage else None) for n in names for on in (False, True)]
    with ProcessPoolExecutor(a.jobs, initializer=_load, initargs=(a.bag, cfg, a.lo)) as ex:
        res = list(ex.map(_run, jobs))

    g = res[0]["gap"]
    print(f"{a.bag}   GNSS outage {g[0]:.0f}-{g[1]:.0f} s, GNSS sigma x{a.gnss_scale:g}")
    print("                              |  horizontal error [m]            |  step [m]       | rejected    |")
    print("  scenario         window [s]  handling |  outage max  whole max   end   in 3s |  filter  smooth | LiDAR GNSS |")
    for (n, on, *_), r in zip(jobs, res):
        m = (r["t"] >= g[0]) & (r["t"] <= g[1])
        print(f"  {n:<15}  {r['win'][0]:4.0f}-{r['win'][1]:<4.0f}    {'on ' if on else 'off'}   |   {r['e'][m].max():6.2f}     {r['e'].max():6.2f}  {r['e'][-1]:6.2f}  {r['in3'] * 100:5.1f} |"
              f"  {r['step']:6.2f}  {r['sstep']:5.2f} | {r['lo_rej']:4d}  {r['g_rej']:4d} |")
    print("\n  sensor state (handling on), s after first GT:")
    for (n, on, *_), r in zip(jobs, res):
        if on:
            k = np.flatnonzero(np.r_[True, np.diff(r["mode"]) != 0])
            t = np.r_[r["mode_t"][k], r["mode_t"][-1]]
            seg = [(offline.MODES[r["mode"][i]], p, q) for i, p, q in zip(k, t[:-1], t[1:]) if q - p >= 2]
            print(f"    {n:<15} " + ", ".join(f"{p:.0f}-{q:.0f} {x}" for x, p, q in seg))
    if a.plot:
        plot(a.plot, names, res)
        print("wrote", a.plot)
    return 0


def plot(path, names, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(3, 2, figsize=(16, 11), sharex=True)
    for i, (n, x) in enumerate(zip(names, ax.ravel())):
        off, on = res[2 * i], res[2 * i + 1]
        x.axvspan(*on["gap"], color="tab:red", alpha=0.08, label="no GNSS")
        if n != "no fault":
            x.axvspan(*on["win"], color="tab:purple", alpha=0.15, label="fault")
        x.plot(off["t"], off["e"], c="tab:gray", lw=1.2, label="handling off")
        x.plot(on["t"], on["e"], c="tab:blue", lw=1.4, label="handling on")
        x.plot(on["t"], on["es"], c="tab:orange", lw=1, ls="--", label="handling on, smooth output")
        x.set_title(n); x.grid(alpha=0.3); x.set_ylabel("horizontal error [m]"); x.set_ylim(bottom=0)
        x.legend(fontsize=8, loc="upper left")
    for x in ax[-1]:
        x.set_xlabel("t [s]")
    f.tight_layout(); f.savefig(path, dpi=110)


if __name__ == "__main__":
    sys.exit(main())
