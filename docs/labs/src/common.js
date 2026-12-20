// ---- shared helpers for the lab pages (inlined into every page by scripts/labs/build_labs.py) ----
const C = { blue: "#257de0", orange: "#f47230", green: "#14a37f", purple: "#7b4fd6", red: "#d03b3b",
            gray: "#9aa3ad", ink: "#191919", ink2: "#555", grid: "#e6e9ee", yellow: "#e0a800" };

function rng(seed) {                    // mulberry32, deterministic
  let a = seed >>> 0;
  const u = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  u.n = () => { let x = 0, y = 0; while (x === 0) x = u(); y = u();
    return Math.sqrt(-2 * Math.log(x)) * Math.cos(2 * Math.PI * y); };
  return u;
}
const sum = a => a.reduce((s, v) => s + v, 0);
const mean = a => a.length ? sum(a) / a.length : NaN;
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
const quant = (a, q) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y);
  const i = (s.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); };
const median = a => quant(a, 0.5);
function corr(a, b) { const ma = mean(a), mb = mean(b); let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return sab / Math.sqrt(saa * sbb); }
function interp(xs, ys, x) {            // xs ascending
  if (x <= xs[0]) return ys[0]; if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0, hi = xs.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  const f = (x - xs[lo]) / (xs[hi] - xs[lo]); return ys[lo] + f * (ys[hi] - ys[lo]); }
const fmt = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const $ = id => document.getElementById(id);

// tabs: <nav class="tabs"><button data-t="a">..</button></nav> + <section class="tab" id="a">
function initTabs(onShow) {
  const bs = [...document.querySelectorAll("nav.tabs button")];
  const show = t => { bs.forEach(b => b.classList.toggle("on", b.dataset.t === t));
    document.querySelectorAll(".tab").forEach(s => s.classList.toggle("on", s.id === t));
    if (onShow) onShow(t); };
  bs.forEach(b => b.onclick = () => show(b.dataset.t));
  show(bs[0].dataset.t);
}

// slider: <div class="ctl"><label>name <b id="xv"></b></label><input id="x" type="range"></div>
function slider(id, fmtFn, onChange) {
  const el = $(id), out = $(id + "v");
  const upd = () => { if (out) out.textContent = fmtFn(+el.value); onChange(); };
  el.addEventListener("input", upd);
  if (out) out.textContent = fmtFn(+el.value);
  return () => +el.value;
}

// ---- minimal canvas plot ----
class Plot {
  constructor(canvas, h = 260) {
    this.cv = canvas; this.h = h; this.pad = { l: 72, r: 16, t: 26, b: 44 };
    canvas.style.height = h + "px";
    this.onDrag = null; this.onClick = null; this.dragging = false;
    canvas.addEventListener("mousedown", e => { this.dragging = true; this._ev(e, "down"); });
    window.addEventListener("mouseup", () => { this.dragging = false; });
    canvas.addEventListener("mousemove", e => { if (this.dragging) this._ev(e, "move"); });
    canvas.addEventListener("click", e => { if (this.onClick) { const p = this._xy(e); this.onClick(p.x, p.y); } });
  }
  _xy(e) { const r = this.cv.getBoundingClientRect(); const px = e.clientX - r.left, py = e.clientY - r.top;
    return { x: this.ix(px), y: this.iy(py), px, py }; }
  _ev(e, kind) { if (this.onDrag) { const p = this._xy(e); this.onDrag(p.x, p.y, kind); } }
  ticks(lo, hi, n = 6) {
    const span = hi - lo, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
    const out = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  draw(o) {
    const dpr = window.devicePixelRatio || 1, W = this.cv.clientWidth, H = this.h;
    this.cv.width = W * dpr; this.cv.height = H * dpr;
    const g = this.cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const p = this.pad, pw = W - p.l - p.r, ph = H - p.t - p.b;
    const [x0, x1] = o.xlim, [y0, y1] = o.ylim;
    this.X = x => p.l + (x - x0) / (x1 - x0) * pw; this.Y = y => p.t + (1 - (y - y0) / (y1 - y0)) * ph;
    this.ix = px => x0 + (px - p.l) / pw * (x1 - x0); this.iy = py => y0 + (1 - (py - p.t) / ph) * (y1 - y0);
    const X = this.X, Y = this.Y;
    g.font = "12px NanumGothic, sans-serif"; g.lineWidth = 1;
    // grid + ticks
    g.strokeStyle = C.grid; g.fillStyle = C.ink2; g.textAlign = "center"; g.textBaseline = "top";
    for (const t of (o.xticks || this.ticks(x0, x1))) { g.beginPath(); g.moveTo(X(t), p.t); g.lineTo(X(t), p.t + ph); g.stroke();
      g.fillText(o.xfmt ? o.xfmt(t) : String(t).replace("-", "−"), X(t), p.t + ph + 5); }
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const t of (o.yticks || this.ticks(y0, y1, 5))) { g.beginPath(); g.moveTo(p.l, Y(t)); g.lineTo(p.l + pw, Y(t)); g.stroke();
      g.fillText(o.yfmt ? o.yfmt(t) : String(t).replace("-", "−"), p.l - 6, Y(t)); }
    g.strokeStyle = "#b9c0ca"; g.strokeRect(p.l, p.t, pw, ph);
    // labels
    g.fillStyle = C.ink; g.textAlign = "center"; g.textBaseline = "bottom";
    if (o.xlabel) g.fillText(o.xlabel, p.l + pw / 2, H - 4);
    if (o.title) { g.font = "bold 13px NanumGothic, sans-serif"; g.textAlign = "left"; g.fillText(o.title, p.l, p.t - 7);
      g.font = "12px NanumGothic, sans-serif"; }
    if (o.ylabel) { g.save(); g.translate(14, p.t + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = "center";
      g.textBaseline = "middle"; g.fillText(o.ylabel, 0, 0); g.restore(); }
    g.save(); g.beginPath(); g.rect(p.l, p.t, pw, ph); g.clip();
    for (const b of (o.bands || [])) { g.fillStyle = b.color; g.fillRect(X(b.x0), p.t, X(b.x1) - X(b.x0), ph); }
    for (const s of (o.series || [])) this._series(g, s);
    for (const h of (o.hlines || [])) this._line(g, p.l, Y(h.y), p.l + pw, Y(h.y), h);
    for (const v of (o.vlines || [])) this._line(g, X(v.x), p.t, X(v.x), p.t + ph, v);
    g.restore();
    for (const h of (o.hlines || [])) if (h.label) this._label(g, h.label, p.l + pw - 4, Y(h.y) - 3, "right", "bottom", h.color);
    for (const v of (o.vlines || [])) if (v.label) this._label(g, v.label, X(v.x) + 4, p.t + 3 + (v.dy || 0), v.align || "left", "top", v.color);
    for (const t of (o.texts || [])) this._label(g, t.s, X(t.x), Y(t.y), t.align || "left", t.base || "middle", t.color, t.bold);
    if (o.legend) this._legend(g, o.legend, p.l + pw, p.t);
  }
  _line(g, a, b, c, d, o) { g.strokeStyle = o.color || C.ink2; g.lineWidth = o.w || 1.5; g.setLineDash(o.dash || []);
    g.beginPath(); g.moveTo(a, b); g.lineTo(c, d); g.stroke(); g.setLineDash([]); }
  _label(g, s, x, y, align, base, color, bold) { g.font = (bold ? "bold " : "") + "12px NanumGothic, sans-serif";
    g.textAlign = align; g.textBaseline = base; const w = g.measureText(s).width;
    const bx = align === "right" ? x - w : align === "center" ? x - w / 2 : x;
    const by = base === "bottom" ? y - 14 : base === "middle" ? y - 7 : y;
    g.fillStyle = "rgba(255,255,255,.85)"; g.fillRect(bx - 2, by - 1, w + 4, 16);
    g.fillStyle = color || C.ink; g.fillText(s, x, y); }
  _legend(g, items, right, top) {
    g.font = "12px NanumGothic, sans-serif"; const ws = items.map(i => g.measureText(i.s).width + 26);
    const W = Math.max(...ws) + 8, H = items.length * 17 + 6; const x = right - W - 4, y = top + 4;
    g.fillStyle = "rgba(255,255,255,.9)"; g.fillRect(x, y, W, H); g.strokeStyle = C.grid; g.strokeRect(x, y, W, H);
    items.forEach((it, k) => { const yy = y + 12 + k * 17; g.fillStyle = it.color; g.strokeStyle = it.color;
      if (it.dot) { g.beginPath(); g.arc(x + 12, yy, 4, 0, 7); g.fill(); }
      else { g.lineWidth = 2; g.setLineDash(it.dash || []); g.beginPath(); g.moveTo(x + 4, yy); g.lineTo(x + 20, yy); g.stroke(); g.setLineDash([]); }
      g.fillStyle = C.ink; g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(it.s, x + 24, yy); });
  }
  _series(g, s) {
    const X = this.X, Y = this.Y; g.strokeStyle = g.fillStyle = s.color || C.blue; g.lineWidth = s.w || 2;
    if (s.type === "dots") { const r = s.r || 2.5;
      for (let i = 0; i < s.x.length; i++) { g.fillStyle = s.colors ? s.colors[i] : (s.color || C.blue);
        g.beginPath(); g.arc(X(s.x[i]), Y(s.y[i]), r, 0, 7); g.fill(); } }
    else if (s.type === "bars") { const w = s.width;
      for (let i = 0; i < s.x.length; i++) { const x0 = X(s.x[i]), x1 = X(s.x[i] + w);
        g.fillStyle = s.colors ? s.colors[i] : (s.color || C.blue); g.fillRect(x0 + 0.5, Y(s.y[i]), Math.max(1, x1 - x0 - 1), Y(0) - Y(s.y[i])); } }
    else if (s.type === "step") { g.setLineDash(s.dash || []); g.beginPath();
      for (let i = 0; i < s.x.length; i++) { const px = X(s.x[i]), py = Y(s.y[i]);
        if (i === 0) g.moveTo(px, py); else { g.lineTo(px, Y(s.y[i - 1])); g.lineTo(px, py); } } g.stroke(); g.setLineDash([]); }
    else { g.setLineDash(s.dash || []); g.beginPath(); let pen = false;
      for (let i = 0; i < s.x.length; i++) { const v = s.y[i]; if (v === null || Number.isNaN(v)) { pen = false; continue; }
        const px = X(s.x[i]), py = Y(v); if (!pen) { g.moveTo(px, py); pen = true; } else g.lineTo(px, py); }
      g.stroke(); g.setLineDash([]); }
  }
}
function hist(vals, lo, hi, n) { const w = (hi - lo) / n, c = new Array(n).fill(0);
  for (const v of vals) { const k = Math.floor((v - lo) / w); if (k >= 0 && k < n) c[k]++; }
  return { x: c.map((_, i) => lo + i * w), y: c, width: w }; }
function niceMax(v) { if (v <= 0) return 1; const m = 10 ** Math.floor(Math.log10(v)); return Math.ceil(v / m * 1.15) * m; }
