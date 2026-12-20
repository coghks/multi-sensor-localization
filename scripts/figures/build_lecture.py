#!/usr/bin/env python3
"""Build the weeks 1-4 lecture PDF from docs/lecture/lecture.html and check every slide's layout.

    python scripts/figures/build_lecture.py                 # -> docs/lecture/lecture_weeks1-4.pdf
    python scripts/figures/build_lecture.py --png /tmp/pages  # also one PNG per slide (for review)

- Figures come from docs/figures/lecture/. A missing figure (e.g. real-data figures not yet
  generated on the PC) becomes a grey placeholder box that names the command to make it.
- Layout check (in the browser, after fonts load): every text block / figure must stay inside
  its slide, must not overflow its own box, and must not overlap another block. Problems are
  printed per slide; the build still writes the PDF so the pages can be inspected.
Needs: playwright (Chromium), koreanize-matplotlib (NanumGothic font files).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "lecture" / "lecture.html"
FIG = ROOT / "docs" / "figures" / "lecture"

FIT_JS = r"""
(() => {
  // grow every figure on a slide (8 px steps) as long as the slide content still fits;
  // the max-height written in the html is only the starting size
  const out = [];
  document.querySelectorAll('.slide').forEach((s, i) => {
    const imgs = [...s.querySelectorAll('img.fig')];
    if (!imgs.length) return;
    const limit = s.getBoundingClientRect().top + 720 - 30;
    const fits = () => [...s.querySelectorAll('*')].every(e => {
      if (e.classList.contains('ch')) return true;
      return e.getBoundingClientRect().bottom <= limit;
    });
    const start = imgs.map(m => m.getBoundingClientRect().height);
    for (let k = 0; k < 60; k++) {
      const prev = imgs.map(m => m.style.maxHeight);
      imgs.forEach(m => { m.style.maxHeight = (m.getBoundingClientRect().height + 8) + 'px'; });
      if (!fits()) { imgs.forEach((m, j) => { m.style.maxHeight = prev[j]; }); break; }
    }
    out.push([i + 1, start.map(Math.round), imgs.map(m => Math.round(m.getBoundingClientRect().height))]);
  });
  return out;
})()
"""


CHECK_JS = r"""
() => {
  const out = [];
  const sel = 'h1,h2,h3,p,li,img,table,pre,.box,.ph,.q,.cap';
  document.querySelectorAll('.slide').forEach((s, i) => {
    const sr = s.getBoundingClientRect();
    const els = [...s.querySelectorAll(sel)].filter(e => e.offsetParent !== null);
    const issues = [];
    for (const e of els) {
      const r = e.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) continue;
      if (r.left < sr.left - 1 || r.top < sr.top - 1 || r.right > sr.right + 1 || r.bottom > sr.bottom + 1)
        issues.push('outside slide: ' + e.tagName + ' ' + (e.innerText || e.getAttribute('src') || '').slice(0, 40));
      if (e.tagName !== 'IMG' && (e.scrollWidth > e.clientWidth + 2 || e.scrollHeight > e.clientHeight + 2)
          && getComputedStyle(e).overflow !== 'visible')
        issues.push('overflows its box: ' + e.tagName + ' ' + (e.innerText || '').slice(0, 40));
    }
    // overlap between blocks that are not nested in each other
    const blocks = els.filter(e => ['IMG', 'TABLE', 'PRE', 'H2', 'P', 'LI'].includes(e.tagName)
                                   || e.classList.contains('box') || e.classList.contains('ph'));
    for (let a = 0; a < blocks.length; a++) for (let b = a + 1; b < blocks.length; b++) {
      const A = blocks[a], B = blocks[b];
      if (A.contains(B) || B.contains(A)) continue;
      const ra = A.getBoundingClientRect(), rb = B.getBoundingClientRect();
      const ox = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left);
      const oy = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
      if (ox > 2 && oy > 2)
        issues.push('overlap: ' + A.tagName + ' "' + (A.innerText || A.getAttribute('src') || '').slice(0, 25)
                    + '" x ' + B.tagName + ' "' + (B.innerText || B.getAttribute('src') || '').slice(0, 25) + '"');
    }
    const title = (s.querySelector('h1,h2') || {innerText: ''}).innerText.slice(0, 40);
    out.push({i: i + 1, title, issues});
  });
  return out;
}
"""


def font_dir() -> Path:
    import koreanize_matplotlib  # noqa: F401  (registers NanumGothic with matplotlib)
    from matplotlib import font_manager
    return Path(font_manager.findfont("NanumGothic", fallback_to_default=False)).parent


def prepare(html: str) -> tuple[str, list[str]]:
    missing = []

    def sub(m):
        tag, src = m.group(0), m.group(1)
        name = Path(src).name
        if (FIG / name).exists():
            return tag.replace(src, (FIG / name).as_uri())
        missing.append(name)
        seq = name.split("_")[0]
        cfg = {"20190428": "urbannav_20190428", "mu1": "urbannav_mu1"}.get(seq, "")
        cmd = (f"python scripts/figures/data_figs.py ~/data/bags/{cfg} config/{cfg}.yaml" if cfg
               else "python scripts/figures/concept_figs.py")
        return (f'<div class="ph">실데이터 그림 자리: <b>{name}</b><br>'
                f'<span>PC에서 생성: {cmd}</span></div>')

    html = re.sub(r'<img[^>]*src="([^"]+\.png)"[^>]*>', sub, html)
    # Chromium resolves "NanumGothic" through fontconfig: make sure the files are installed there
    # (data-URI / file:// @font-face loads of these TTFs fail in headless Chromium)
    import shutil, subprocess
    user_fonts = Path.home() / ".fonts"
    if not (user_fonts / "NanumGothic.ttf").exists():
        user_fonts.mkdir(exist_ok=True)
        for f in font_dir().glob("NanumGothic*.ttf"):
            shutil.copy(f, user_fonts / f.name)
        subprocess.run(["fc-cache", "-f"], check=False, capture_output=True)
    return html, missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC), help="lecture html (default: weeks 1-4)")
    ap.add_argument("--out", help="pdf path (default: weeks 1-4 pdf, or <src>.pdf)")
    ap.add_argument("--png", help="directory for one PNG per slide")
    a = ap.parse_args()
    src = Path(a.src)
    if a.out is None:
        a.out = str(ROOT / "docs" / "lecture" / "lecture_weeks1-4.pdf") if src == SRC \
            else str(src.with_suffix(".pdf"))
    html, missing = prepare(src.read_text())
    tmp = ROOT / "docs" / "lecture" / ".build.html"
    tmp.write_text(html)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:  # noqa: BLE001  (python playwright build differs from the installed browser)
            import glob
            exe = (glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome") or [None])[0]
            b = p.chromium.launch(executable_path=exe)
        pg = b.new_page(viewport={"width": 1280, "height": 720})
        pg.goto(tmp.as_uri())
        pg.evaluate("document.fonts.ready")
        pg.wait_for_timeout(300)
        bad_fonts = pg.evaluate("""(() => { const c = document.createElement('canvas').getContext('2d');
            const w = f => { c.font = f; return c.measureText('가나다라마바사').width; };
            return w('20px NanumGothic, monospace') === w('20px monospace') ? ['NanumGothic'] : []; })()""")
        if bad_fonts:
            print("WARNING: fonts not loaded:", bad_fonts)
        grown = pg.evaluate(FIT_JS)
        print("figure heights (slide, before, after):", grown)
        res = pg.evaluate(CHECK_JS)
        bad = 0
        for r in res:
            if r["issues"]:
                bad += 1
                print(f"[slide {r['i']:2d}] {r['title']}")
                for s in r["issues"]:
                    print("    -", s)
        print(f"layout: {len(res)} slides, {bad} with issues; missing figures: {len(missing)}")
        for m in missing:
            print("    missing", m)
        pg.pdf(path=a.out, width="1280px", height="720px", print_background=True,
               margin=dict(top="0", bottom="0", left="0", right="0"))
        print("wrote", a.out)
        if a.png:
            d = Path(a.png)
            d.mkdir(parents=True, exist_ok=True)
            for k, el in enumerate(pg.query_selector_all(".slide")):
                el.screenshot(path=str(d / f"slide_{k + 1:02d}.png"))
            print("wrote", d)
        b.close()
    tmp.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
