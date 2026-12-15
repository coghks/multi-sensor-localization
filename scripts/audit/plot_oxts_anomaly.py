#!/usr/bin/env python3
"""Figure for report 2.2.1: OXTS resend / late-arrival / loss around idx 1028-1070.

Usage:
    python plot_oxts_anomaly.py ~/data/kitti_raw/2011_09_26/2011_09_26_drive_0005_extract [out.png]
    python plot_oxts_anomaly.py --snapshot [out.png]   # values printed by a local run (2026-12-14)

Panels
  (a) file order: stamp vs file index -> the sawtooth is the "tangle"
  (b) sorted by stamp: rows that share a stamp stack in one column -> how duplicates are found
  (c) cleaned timeline: offline vs real-time policy, kept / late / lost samples
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    import koreanize_matplotlib  # noqa: F401  (Korean font)
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitti_ts_audit import load_ts, nonadjacent_dups  # noqa: E402

I0, I1, REF = 1028, 1070, 1035  # window, stamp origin
STEP_NS = 10_000_000

# step = (t[i] - t[1035]) / 10 ms, idx 1028..1070, from the local run of 2026-12-14
SNAPSHOT = [-18.99, -17.99, -16.98, -4.00, -3.00, -2.00, -1.00, 0.00, 1.02, 2.00, 3.00, 4.00,
            5.00, 0.00, 1.02, 2.00, 3.00, 4.00, 5.00, 6.00, 1.02, 2.00, 3.00, 4.00, 5.00, 6.00,
            7.00, 8.00, 9.01, 10.00, 11.00, 12.00, 19.00, 20.00, 21.02, 16.00, 17.01, 18.00,
            19.00, 20.00, 21.02, 22.00, 23.00]

# palette: dataviz reference instance (light)
C_ORIG, C_DUP, C_LATE = "#257de0", "#f47230", "#00b894"
C_LOST, C_INK, C_INK2, C_GRID = "#dc3c3d", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def classify(t: np.ndarray, same_value=None):
    """Per row: 'orig' | 'dup' (re-record of an earlier row) | 'late' (older than max seen)."""
    dup_rows = {j for i, j in nonadjacent_dups(t) if same_value is None or same_value(i, j)}
    kind, tmax = [], -np.inf
    for k, tk in enumerate(t):
        if k in dup_rows:
            kind.append("dup")
        elif tk < tmax:
            kind.append("late")
        else:
            kind.append("orig")
        tmax = max(tmax, tk)
    return kind


def plot(step: np.ndarray, kind: list, out: Path, source: str) -> None:
    idx = np.arange(I0, I0 + step.size)
    col = {"orig": C_ORIG, "dup": C_DUP, "late": C_LATE}
    name = {"orig": "원본", "dup": "재전송 (값까지 동일)", "late": "늦게 도착 (유효)"}

    fig, ax = plt.subplots(3, 1, figsize=(11, 12.5),
                           gridspec_kw={"height_ratios": [1.15, 1.15, 0.7]})
    fig.subplots_adjust(hspace=0.5, left=0.08, right=0.97, top=0.91, bottom=0.05)
    fig.suptitle("KITTI 2011_09_26_drive_0005 OXTS — idx 1028~1070 타임스탬프 이상",
                 fontsize=14, color=C_INK, x=0.08, ha="left", y=0.975)
    fig.text(0.08, 0.945, f"1 step = 10 ms, idx 1035 = 0 step · 데이터: {source}",
             fontsize=9, color=C_INK2)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(C_INK2)
        a.tick_params(colors=C_INK2, labelsize=9)
        a.grid(color=C_GRID, lw=0.8)
        a.set_axisbelow(True)

    # (a) file order
    a = ax[0]
    a.set_title("(a) 파일 순서대로 본 스탬프 — 톱니 모양이 '꼬임'", loc="left", fontsize=11, color=C_INK)
    a.plot(idx, step, color=C_INK2, lw=1, zorder=1)
    for k in ("orig", "dup", "late"):
        m = np.array([x == k for x in kind])
        a.scatter(idx[m], step[m], s=34, color=col[k], edgecolor="white", lw=1.2, zorder=3, label=name[k])
    dt = np.diff(step)
    for k in np.where(np.abs(dt - 1) > 0.5)[0]:
        txt = f"{dt[k] * 10:+.0f} ms"
        if dt[k] > 0:  # forward jump = loss: label left of the jump midpoint
            xy, off, ha = ((idx[k] + idx[k + 1]) / 2, (step[k] + step[k + 1]) / 2), (-6, 0), "right"
        else:          # reversal: label under the landing point
            xy, off, ha = (idx[k + 1], step[k + 1]), (6, -14), "left"
        a.annotate(txt, xy, xytext=off, textcoords="offset points", ha=ha, va="center",
                   fontsize=8.5, color=C_LOST if dt[k] > 0 else C_INK)
    a.set_xlabel("파일 인덱스 (기록 순서)", fontsize=9, color=C_INK2)
    a.set_ylabel("스탬프 [step]", fontsize=9, color=C_INK2)
    a.legend(loc="upper left", fontsize=9, frameon=False)

    # (b) sorted by stamp
    a = ax[1]
    a.set_title("(b) 스탬프로 정렬 — 같은 시각 열에 여러 행이 쌓이면 중복 (탐지 방법)",
                loc="left", fontsize=11, color=C_INK)
    rs = np.round(step).astype(int)
    for s in np.unique(rs):
        rows = idx[rs == s]
        if rows.size > 1:
            a.plot([s, s], [rows.min(), rows.max()], color=C_DUP, lw=2, alpha=0.5, zorder=1)
            a.annotate(f"×{rows.size}", (s, rows.max()), xytext=(0, -13), textcoords="offset points",
                       ha="center", fontsize=8.5, color=C_INK)
    for k in ("orig", "dup", "late"):
        m = np.array([x == k for x in kind])
        a.scatter(step[m], idx[m], s=34, color=col[k], edgecolor="white", lw=1.2, zorder=3)
    for lo, hi in _missing(rs):
        a.axvspan(lo - 0.5, hi + 0.5, color=C_LOST, alpha=0.08, lw=0)
    a.set_xlabel("스탬프 [step]  (빨간 띠 = 어느 행에도 없는 시각)", fontsize=9, color=C_INK2)
    a.set_ylabel("파일 인덱스", fontsize=9, color=C_INK2)
    a.invert_yaxis()

    # (c) cleaned timeline
    a = ax[2]
    a.set_title("(c) 정리 후 타임라인 — 정책에 따라 남는 샘플과 구멍", loc="left", fontsize=11, color=C_INK)
    uniq = sorted(set(rs[[x != "dup" for x in kind]]))
    late = set(rs[[x == "late" for x in kind]])
    full = np.arange(rs.min(), rs.max() + 1)
    for y, policy, drop_late in ((1, "오프라인", False), (0, "실시간", True)):
        have = [s for s in uniq if not (drop_late and s in late)]
        for s in full:
            if s in have:
                a.scatter(s, y, s=40, color=C_LATE if s in late else C_ORIG, edgecolor="white", lw=1.2, zorder=3)
            else:
                a.scatter(s, y, s=40, marker="x", color=C_LOST, lw=1.6, zorder=3)
        for lo, hi in _missing(np.array(have)):
            a.annotate(f"구멍 {(hi - lo + 2) * 10} ms ({hi - lo + 1}개)", ((lo + hi) / 2, y),
                       xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=C_LOST)
    a.scatter([], [], s=40, color=C_ORIG, label="보존")
    a.scatter([], [], s=40, color=C_LATE, label="늦게 온 샘플 (실시간에선 폐기)")
    a.scatter([], [], marker="x", color=C_LOST, label="손실")
    a.legend(loc="upper left", fontsize=9, frameon=False, ncol=3)
    a.set_yticks([1, 0], ["오프라인", "실시간"])
    a.set_ylim(-0.6, 2.2)
    a.set_xlabel("스탬프 [step]", fontsize=9, color=C_INK2)

    fig.savefig(out, dpi=150)
    print(f"saved: {out}")


def _missing(present: np.ndarray):
    """Contiguous runs of integer steps absent from `present` within its range."""
    p = set(present.tolist())
    runs, s = [], None
    for x in range(min(p), max(p) + 1):
        if x not in p and s is None:
            s = x
        if x in p and s is not None:
            runs.append((s, x - 1))
            s = None
    return runs


def main() -> None:
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    out = Path(args[1]) if len(args) > 1 else Path("oxts_anomaly.png")
    if args[0] == "--snapshot":
        step = np.array(SNAPSHOT)
        kind = classify(np.round(step * STEP_NS).astype(np.int64))
        source = "로컬 실행 출력 (2026-12-14) 스냅샷"
    else:
        d = Path(args[0]).expanduser() / "oxts"
        t = load_ts(d / "timestamps.txt")

        def same(i, j):
            return (d / f"data/{i:010d}.txt").read_text() == (d / f"data/{j:010d}.txt").read_text()

        kind_all = classify(t, same)
        t, kind = t[I0:I1 + 1], kind_all[I0:I1 + 1]
        step = (t - t[REF - I0]) / STEP_NS
        source = str(Path(args[0]).name)
    plot(step, kind, out, source)


if __name__ == "__main__":
    main()
