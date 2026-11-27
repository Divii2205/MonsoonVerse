// The map stage: a smooth field on canvas, wind-flow particles, and an SVG overlay (borders, cities, highlights).
import { lut } from "./colors.js";

const LON0 = 65, LON1 = 101, LAT0 = 6, LAT1 = 38;           // grid cell edges
const KX = Math.cos(22 * Math.PI / 180);                    // shrink longitude at India's mid-latitude
const H = 32, W = 36;

export class MapStage {
  constructor(wrap, meta) {
    this.wrap = wrap; this.meta = meta;
    this.field = wrap.querySelector("#field"); this.flow = wrap.querySelector("#flow"); this.svg = wrap.querySelector("#overlay");
    this.off = document.createElement("canvas"); this.off.width = W; this.off.height = H;
    this.offB = document.createElement("canvas"); this.offB.width = W; this.offB.height = H;
    this.land = meta.landArr;
    this.particles = []; this.wind = null; this.flowOn = true; this.swipe = 0.5; this.mode = "single";
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    new ResizeObserver(() => this.resize()).observe(wrap);
    this.resize();
    this._loop = this._loop.bind(this); requestAnimationFrame(this._loop);
  }

  // ---- geometry ----
  resize() {
    const r = this.wrap.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const pad = 12, aw = r.width - 2 * pad, ah = r.height - 2 * pad;
    const k = Math.min(aw / ((LON1 - LON0) * KX), ah / (LAT1 - LAT0));
    this.box = { w: (LON1 - LON0) * KX * k, h: (LAT1 - LAT0) * k };
    this.box.x = (r.width - this.box.w) / 2; this.box.y = (r.height - this.box.h) / 2;
    this.k = k; this.cw = r.width; this.ch = r.height;
    for (const c of [this.field, this.flow]) {
      c.width = r.width * dpr; c.height = r.height * dpr; c.style.width = r.width + "px"; c.style.height = r.height + "px";
      c.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    this.svg.setAttribute("width", r.width); this.svg.setAttribute("height", r.height);
    this.drawOverlay(); this.draw(); this.seed();
  }
  px(lon, lat) { return [this.box.x + (lon - LON0) * KX * this.k, this.box.y + (LAT1 - lat) * this.k]; }
  lonlat(x, y) { return [LON0 + (x - this.box.x) / (KX * this.k), LAT1 - (y - this.box.y) / this.k]; }
  cell(lon, lat) {
    const i = Math.round(lat - 6.5), j = Math.round(lon - 65.5);
    return i >= 0 && i < H && j >= 0 && j < W ? [i, j] : null;
  }

  // ---- static overlay ----
  _path(rings) {
    return rings.map(r => "M" + r.map(([lo, la]) => this.px(lo, la).map(v => v.toFixed(1)).join(",")).join("L")).join("");
  }
  drawOverlay() {
    const g = this.meta.geo;
    let h = "";
    for (let lo = 70; lo <= 100; lo += 10) { const [x0, y0] = this.px(lo, LAT0), [, y1] = this.px(lo, LAT1);
      h += `<line class="grat" x1="${x0}" y1="${y0}" x2="${x0}" y2="${y1}"/><text class="grat-t" x="${x0 + 3}" y="${y0 - 4}">${lo}°E</text>`; }
    for (let la = 10; la <= 35; la += 10) { const [x0, y] = this.px(LON0, la), [x1] = this.px(LON1, la);
      h += `<line class="grat" x1="${x0}" y1="${y}" x2="${x1}" y2="${y}"/><text class="grat-t" x="${x0 + 3}" y="${y - 3}">${la}°N</text>`; }
    h += `<path class="nb" d="${this._path(g.neighbours)}"/>`;
    for (const [name, rings] of Object.entries(g.states)) h += `<path class="st" data-state="${name}" d="${this._path(rings)}"/>`;
    h += `<path class="in" d="${this._path(g.india)}"/>`;
    h += `<g id="marks"></g>`;
    for (const c of this.meta.cities) { const [x, y] = this.px(c.lon, c.lat);
      h += `<g class="city"><circle cx="${x}" cy="${y}" r="3"/><text x="${x + 6}" y="${y + 4}">${c.name}</text></g>`; }
    this.svg.innerHTML = h;
    this.marks = this.svg.querySelector("#marks");
    if (this._lastMarks) this.setMarks(this._lastMarks);
  }
  setMarks(list) {               // [{type:'box', box:[la0,la1,lo0,lo1], cls}, {type:'circle', c:[lat,lon,r], cls}]
    this._lastMarks = list;
    if (!this.marks) return;
    let h = "";
    for (const m of list || []) {
      if (m.box) { const [la0, la1, lo0, lo1] = m.box; const [x0, y0] = this.px(lo0 - .5, la1 + .5), [x1, y1] = this.px(lo1 + .5, la0 - .5);
        h += `<rect class="${m.cls}" x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="6"/>`;
        if (m.text) h += `<text class="${m.cls}-t" x="${x0 + 6}" y="${y0 + 15}">${m.text}</text>`; }
      if (m.circle) { const [la, lo, r] = m.circle; const [x, y] = this.px(lo, la); const rr = r * this.k * 1.2;
        h += `<circle class="${m.cls}" cx="${x}" cy="${y}" r="${rr}"/>`;
        if (m.ring) h += `<circle class="ring go ${m.ringCls || ""}" cx="${x}" cy="${y}" r="${rr}" style="transform-origin:${x}px ${y}px"/>`; }
    }
    this.marks.innerHTML = h;
  }
  highlightState(name) {
    this.svg.querySelectorAll(".st.hl").forEach(e => e.classList.remove("hl"));
    if (name) this.svg.querySelectorAll(`.st[data-state="${CSS.escape(name)}"]`).forEach(e => e.classList.add("hl"));
  }

  // ---- field ----
  // spec: {a: Float32Array(H*W), b?: Float32Array (scenario for swipe), scale, lo, hi, gamma, cats?}
  setField(spec) { this.spec = spec; this.draw(); }
  _paint(canvas, arr, spec) {
    const ctx = canvas.getContext("2d"), img = ctx.createImageData(W, H), L = spec.lutArr || (spec.lutArr = lut(spec.scale));
    const span = spec.hi - spec.lo || 1, g = spec.gamma || 1;
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) {
      const v = arr[i * W + j], o = ((H - 1 - i) * W + j) * 4;
      if (!(v > -9000) || Number.isNaN(v)) { img.data[o + 3] = 0; continue; }
      let t;
      if (spec.cats) { const c = spec.cats[Math.round(v)] || "#000000"; img.data[o] = parseInt(c.slice(1, 3), 16); img.data[o + 1] = parseInt(c.slice(3, 5), 16); img.data[o + 2] = parseInt(c.slice(5, 7), 16); }
      else { t = Math.min(1, Math.max(0, (v - spec.lo) / span)); if (g !== 1) t = Math.pow(t, g);
        const k = Math.round(t * 255) * 3; img.data[o] = L[k]; img.data[o + 1] = L[k + 1]; img.data[o + 2] = L[k + 2]; }
      img.data[o + 3] = this.land[i * W + j] > 0.5 ? 255 : (spec.seaAlpha ?? 190);
    }
    ctx.putImageData(img, 0, 0);
  }
  draw() {
    const ctx = this.field.getContext("2d");
    ctx.clearRect(0, 0, this.cw, this.ch);
    if (!this.spec || !this.box) return;
    const { x, y, w, h } = this.box;
    ctx.imageSmoothingEnabled = !this.spec.cats; ctx.imageSmoothingQuality = "high";
    this._paint(this.off, this.spec.a, this.spec);
    ctx.save(); ctx.beginPath(); ctx.roundRect(x, y, w, h, 10); ctx.clip();
    ctx.drawImage(this.off, x, y, w, h);
    if (this.spec.b) {
      this._paint(this.offB, this.spec.b, this.spec);
      const sx = x + w * this.swipe;
      ctx.beginPath(); ctx.rect(sx, y, x + w - sx, h); ctx.clip(); ctx.drawImage(this.offB, x, y, w, h);
    }
    ctx.restore();
  }

  // ---- wind flow ----
  setWind(u, v) { this.wind = u && v ? { u, v } : null; }
  seed() {
    const n = this.reduced ? 0 : Math.round(Math.min(2200, (this.box?.w || 600) * (this.box?.h || 600) / 260));
    this.particles = Array.from({ length: n }, () => this._spawn());
  }
  _spawn() { return { lon: LON0 + Math.random() * (LON1 - LON0), lat: LAT0 + Math.random() * (LAT1 - LAT0), age: Math.random() * 80 }; }
  _uv(lon, lat) {
    const fi = Math.min(H - 1.001, Math.max(0, lat - 6.5)), fj = Math.min(W - 1.001, Math.max(0, lon - 65.5));
    const i = Math.floor(fi), j = Math.floor(fj), a = fi - i, b = fj - j;
    const s = (f) => (f[i * W + j] * (1 - a) * (1 - b) + f[i * W + j + 1] * (1 - a) * b + f[(i + 1) * W + j] * a * (1 - b) + f[(i + 1) * W + j + 1] * a * b);
    return [s(this.wind.u), s(this.wind.v)];
  }
  _loop() {
    const ctx = this.flow.getContext("2d");
    ctx.globalCompositeOperation = "destination-out"; ctx.fillStyle = "rgba(0,0,0,0.10)"; ctx.fillRect(0, 0, this.cw, this.ch);
    ctx.globalCompositeOperation = "source-over";
    if (this.flowOn && this.wind && this.box) {
      ctx.strokeStyle = "rgba(235,244,250,0.55)"; ctx.lineWidth = 1.1; ctx.beginPath();
      for (const p of this.particles) {
        const [u, v] = this._uv(p.lon, p.lat);
        const [x0, y0] = this.px(p.lon, p.lat);
        p.lon += u * 0.016 / KX; p.lat += v * 0.016; p.age++;
        if (p.age > 90 || p.lon < LON0 || p.lon > LON1 || p.lat < LAT0 || p.lat > LAT1 || Math.hypot(u, v) < 0.3) { Object.assign(p, this._spawn(), { age: 0 }); continue; }
        const [x1, y1] = this.px(p.lon, p.lat);
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
      }
      ctx.stroke();
    }
    requestAnimationFrame(this._loop);
  }
}
