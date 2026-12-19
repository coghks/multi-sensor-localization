#!/usr/bin/env python3
"""Bundle docs/labs/src/*.html into self-contained pages in docs/labs/ (shared css/js inlined).

usage: python scripts/labs/build_labs.py [--check]   (--check: open each page in headless Chromium,
       click every tab and report JS errors and text overflowing its box)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "labs" / "src"
OUT = ROOT / "docs" / "labs"


def build() -> list[Path]:
    css = (SRC / "common.css").read_text()
    js = (SRC / "common.js").read_text()
    common = f"<style>\n{css}</style>\n<script>\n{js}</script>"
    out = []
    for f in sorted(SRC.glob("*.html")):
        html = f.read_text().replace("<!--COMMON-->", common)
        dst = OUT / f.name
        dst.write_text(html)
        out.append(dst)
    return out


CHECK_JS = r"""
(() => {
  const bad = [];
  document.querySelectorAll('.tab.on *').forEach(e => {
    const s = getComputedStyle(e);
    if (s.overflow !== 'visible' || e.tagName === 'CANVAS' || e.tagName === 'INPUT') return;
    if (e.scrollWidth > e.clientWidth + 2 && e.clientWidth > 0 && s.display !== 'inline')
      bad.push(e.tagName + '.' + e.className + ': ' + (e.textContent || '').trim().slice(0, 40));
  });
  return bad;
})()
"""


def check(pages: list[Path], shots: Path | None) -> int:
    from playwright.sync_api import sync_playwright
    n_bad = 0
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:  # noqa: BLE001
            import glob
            b = p.chromium.launch(executable_path=glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome")[0])
        for f in pages:
            pg = b.new_page(viewport={"width": 1400, "height": 900})
            errs: list[str] = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
            pg.goto(f.as_uri())
            tabs = pg.query_selector_all("nav.tabs button")
            for k, t in enumerate(tabs):
                t.click()
                pg.wait_for_timeout(250)
                over = pg.evaluate(CHECK_JS)
                for o in over:
                    print(f"  {f.name} tab{k}: overflow {o}")
                n_bad += len(over)
                if shots:
                    shots.mkdir(parents=True, exist_ok=True)
                    pg.screenshot(path=str(shots / f"{f.stem}_{k}.png"), full_page=True)
            for e in errs:
                print(f"  {f.name}: JS error {e}")
            n_bad += len(errs)
            print(f"{f.name}: {len(tabs)} tabs, {len(errs)} JS errors")
            pg.close()
        b.close()
    return n_bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--shots", help="directory for screenshots (with --check)")
    a = ap.parse_args()
    pages = build()
    print("built:", ", ".join(p.name for p in pages))
    if a.check:
        sys.exit(1 if check(pages, Path(a.shots) if a.shots else None) else 0)
