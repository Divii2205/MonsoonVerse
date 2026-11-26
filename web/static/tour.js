// Spotlight walkthrough: dims the page, cuts a glowing hole around the real control, and pins a card next to it.
// The hole and the card glide from step to step, so the tour physically walks across the interface.
export class Tour {
  constructor(steps, hooks = {}) {
    this.steps = steps; this.hooks = hooks; this.i = 0;
    this.el = document.getElementById("tour"); this.hole = document.getElementById("tour-hole"); this.card = document.getElementById("tour-card");
    this.arrow = this.card.querySelector(".tour-arrow");
    document.getElementById("tour-next").onclick = () => this.next();
    document.getElementById("tour-back").onclick = () => this.go(this.i - 1);
    document.getElementById("tour-skip").onclick = () => this.end();
    this._key = e => { if (this.el.hidden) return;
      if (e.key === "Escape") this.end(); else if (e.key === "ArrowRight" || e.key === "Enter") { e.preventDefault(); this.next(); }
      else if (e.key === "ArrowLeft") this.go(this.i - 1); };
    document.addEventListener("keydown", this._key);
    window.addEventListener("resize", () => !this.el.hidden && this.place());
  }
  start() { this.el.hidden = false; this.go(0); }
  end() { this.el.hidden = true; this.hooks.onEnd?.(); }
  next() { this.i >= this.steps.length - 1 ? this.end() : this.go(this.i + 1); }
  async go(i) {
    if (i < 0 || i >= this.steps.length) return;
    this.i = i; const s = this.steps[i];
    this.card.classList.add("fade");
    if (s.before) await s.before();
    await new Promise(r => setTimeout(r, 120));
    document.getElementById("tour-step").textContent = `Step ${i + 1} of ${this.steps.length}`;
    document.getElementById("tour-title").textContent = s.title;
    document.getElementById("tour-body").innerHTML = s.body +
      `<div class="tour-dots">${this.steps.map((_, k) => `<i class="${k === i ? "on" : ""}"></i>`).join("")}</div>`;
    document.getElementById("tour-back").disabled = i === 0;
    document.getElementById("tour-next").textContent = i === this.steps.length - 1 ? "Start exploring" : "Next";
    this.place();
    this.card.classList.remove("fade");
    document.getElementById("tour-next").focus({ preventScroll: true });
  }
  place() {
    const s = this.steps[this.i], vw = innerWidth, vh = innerHeight, cw = this.card.offsetWidth, chh = this.card.offsetHeight;
    const t = s.target && document.querySelector(s.target);
    if (!t) {                                   // centred step: no hole
      Object.assign(this.hole.style, { left: vw / 2 + "px", top: vh / 2 + "px", width: "0px", height: "0px" });
      this.hole.classList.add("center"); this.arrow.style.display = "none";
      Object.assign(this.card.style, { left: (vw - cw) / 2 + "px", top: (vh - chh) / 2 + "px" });
      return;
    }
    t.scrollIntoView?.({ block: "nearest" });
    const r = t.getBoundingClientRect(), p = s.pad ?? 8;
    const hole = { x: Math.max(4, r.left - p), y: Math.max(4, r.top - p), w: Math.min(vw - 8, r.width + 2 * p), h: Math.min(vh - 8, r.height + 2 * p) };
    this.hole.classList.remove("center");
    Object.assign(this.hole.style, { left: hole.x + "px", top: hole.y + "px", width: hole.w + "px", height: hole.h + "px" });
    const gap = 16, fits = {
      right: hole.x + hole.w + gap + cw < vw, left: hole.x - gap - cw > 0,
      bottom: hole.y + hole.h + gap + chh < vh, top: hole.y - gap - chh > 0 };
    const side = [s.side, "right", "left", "bottom", "top"].find(k => k && fits[k]) || "inside";
    let x, y;
    if (side === "right" || side === "left") {
      x = side === "right" ? hole.x + hole.w + gap : hole.x - gap - cw;
      y = Math.min(vh - chh - 12, Math.max(12, hole.y + hole.h / 2 - chh / 2));
    } else if (side === "bottom" || side === "top") {
      y = side === "bottom" ? hole.y + hole.h + gap : hole.y - gap - chh;
      x = Math.min(vw - cw - 12, Math.max(12, hole.x + hole.w / 2 - cw / 2));
    } else { x = hole.x + hole.w - cw - 16; y = hole.y + 16; }
    Object.assign(this.card.style, { left: x + "px", top: y + "px" });
    const a = this.arrow.style; a.display = side === "inside" ? "none" : "block"; a.left = a.top = a.right = a.bottom = "";
    if (side === "right") { a.left = "-7px"; a.top = Math.min(chh - 24, Math.max(10, hole.y + hole.h / 2 - y - 7)) + "px"; }
    if (side === "left") { a.right = "-7px"; a.top = Math.min(chh - 24, Math.max(10, hole.y + hole.h / 2 - y - 7)) + "px"; }
    if (side === "bottom") { a.top = "-7px"; a.left = Math.min(cw - 24, Math.max(10, hole.x + hole.w / 2 - x - 7)) + "px"; }
    if (side === "top") { a.bottom = "-7px"; a.left = Math.min(cw - 24, Math.max(10, hole.x + hole.w / 2 - x - 7)) + "px"; }
  }
}
