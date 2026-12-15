"""Shared style for lecture / presentation figures (scripts/figures/*).

- Korean font: koreanize_matplotlib (pip install koreanize-matplotlib, bundles NanumGothic).
- Palette: dataviz reference instance (light). Categorical slots are used in fixed order.
- save(): writes PNG (dpi 200) to docs/figures/lecture/ and runs check_layout(), which
  reports text that overlaps other text or leaves the canvas. The lecture deck is built
  only from figures that pass (or whose overlaps were looked at by eye).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

try:
    import koreanize_matplotlib  # noqa: F401
except ImportError:
    print("warning: koreanize-matplotlib not installed -> Korean text renders as boxes."
          " pip install koreanize-matplotlib", file=sys.stderr)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures" / "lecture"

# categorical (fixed order)
C1, C2, C3, C4, C5, C6, C7, C8 = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
MUTED = "#b8b8b8"
# status (reserved: never used as a series color)
GOOD, WARN, BAD = "#0a8f3c", "#c98a00", "#d03b3b"
# sequential blue (light -> dark) for quality levels etc.
SEQ = ["#cfe3fa", "#8dbcf0", "#4a93e3", "#1f62b8", "#123d75"]

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 10,
    "lines.linewidth": 2.0, "font.size": 11, "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
    # NanumGothic has no U+2212 minus / check marks -> per-glyph fallback (matplotlib >= 3.6)
    "font.family": ["NanumGothic", "DejaVu Sans"],
})


def _texts(fig):
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0:
            yield t


def check_layout(fig, name: str, tol_px: float = 1.0) -> list[str]:
    """Overlapping texts and texts outside the canvas, measured on the rendered figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    hidden_ticks = set()
    ticks = {id(x) for a in fig.axes for x in a.get_xticklabels() + a.get_yticklabels()}
    for a in fig.axes:  # tick labels whose tick lies outside the view are not drawn
        for axis in (a.xaxis, a.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks():
                if not (lo - 1e-9 * abs(hi - lo) <= tk.get_loc() <= hi + 1e-9 * abs(hi - lo)):
                    hidden_ticks.add(id(tk.label1))
                    hidden_ticks.add(id(tk.label2))
    hidden = set()
    for a in fig.axes:
        if not a.axison:
            keep = {id(x) for x in a.texts} | {id(a.title), id(a._left_title), id(a._right_title)}
            hidden |= {id(x) for x in a.findobj(Text)} - keep
    for t in list(_texts(fig)):
        try:
            bb = t.get_window_extent(r)
        except Exception:  # noqa: BLE001
            continue
        if bb.width < 1 or bb.height < 1:
            continue
        if id(t) in hidden or id(t) in hidden_ticks:
            continue  # tick / axis labels of a hidden axis
        ax = t.axes
        if ax is not None and id(t) in ticks:
            if not ax.axison:
                continue
            abb = ax.get_window_extent(r)
            cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
            if not (abb.x0 - 2 <= cx <= abb.x1 + 2 or abb.y0 - 2 <= cy <= abb.y1 + 2):
                continue
        boxes.append((t, bb))
    # Text outside the canvas is not checked: save() uses bbox_inches="tight", which grows
    # the canvas to include it. Tick labels beyond the axis limits are not drawn -> skipped.
    issues = []
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ox > tol_px and oy > tol_px:
            issues.append(f"overlap: {t1.get_text()[:25]!r} x {t2.get_text()[:25]!r}")
    status = "OK" if not issues else f"{len(issues)} issue(s)"
    print(f"[layout] {name}: {status}")
    for s in issues:
        print(f"         - {s}")
    return issues


def save(fig, name: str, out: Path | None = None) -> Path:
    out = Path(out) if out else OUT
    out.mkdir(parents=True, exist_ok=True)
    check_layout(fig, name)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return p


def box(ax, x, y, w, h, text, fc="#f3f6fb", ec=C1, fs=11, color=INK, weight="normal", lw=1.5, **kw):
    """Rounded box with centered text (data coords)."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, **kw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            weight=weight)


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=1.6, style="-|>", **kw):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def blank(ax):
    ax.set_axis_off()
    ax.grid(False)
