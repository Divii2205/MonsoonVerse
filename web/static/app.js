// MonsoonVerse web app: state, controls, timeline, readouts and the guided tour.
import { SCALES, IMD, gradientCss } from "./colors.js";
import { MapStage } from "./map.js";
import { Tour } from "./tour.js";

const N = 32 * 36, $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const app = $("#app");

// ---- helpers ------------------------------------------------------------------------------------------------
const f32 = b => { const s = atob(b), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
const slice = (arr, day, ch, nch = 6) => arr.subarray((day * nch + ch) * N, (day * nch + ch + 1) * N);
const fmt = (v, d = 1) => (v == null || !isFinite(v)) ? "–" : v.toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });
const sgn = (v, d = 1) => { const r = Math.round(v * 10 ** d) / 10 ** d; return (r > 0 ? "+" : r < 0 ? "−" : "±") + fmt(Math.abs(r), d); };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function toast(msg, err = false) { const t = $("#toast"); t.textContent = msg; t.classList.toggle("err", err); t.classList.add("on");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("on"), err ? 5200 : 2600); }
async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
  return r.json();
}
function busy(btn, on) { btn.classList.toggle("busy", on); btn.disabled = on; }
function rangeFill(el) { const f = (el.value - el.min) / (el.max - el.min) * 100; el.style.setProperty("--fill", f + "%"); }
function percentile(arrs, p) {
  const v = []; for (const a of arrs) for (let i = 0; i < a.length; i += 3) if (a[i] > -9000 && isFinite(a[i])) v.push(a[i]);
  v.sort((x, y) => x - y); return v.length ? v[Math.floor(clamp(p, 0, 1) * (v.length - 1))] : 0;
}
let WTS = null;
function indiaMean(a) {
  if (!WTS) { WTS = new Float32Array(N); let s = 0; for (let i = 0; i < 32; i++) for (let j = 0; j < 36; j++) { const w = S.meta.landArr[i * 36 + j] > .5 ? Math.cos((6.5 + i) * Math.PI / 180) : 0; WTS[i * 36 + j] = w; s += w; } WTS.sum = s; }
  let t = 0; for (let k = 0; k < N; k++) t += a[k] * WTS[k]; return t / WTS.sum;
}
function animateNumber(el, to, d, suffix = "") {
  const from = parseFloat(el.dataset.v ?? to); el.dataset.v = to; const t0 = performance.now();
  const step = now => { const k = Math.min(1, (now - t0) / 650), e = 1 - Math.pow(1 - k, 3);
    el.firstChild.nodeValue = fmt(from + (to - from) * e, d) + suffix; if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

// ---- layers ---------------------------------------------------------------------------------------------------
const LAYERS = {
  simulate: [
    { id: "rain", name: "Rain", ch: 1, unit: "mm/day", scale: "rain", lo: 0, hi: 40, gamma: .55, d: 1, diffMin: 1 },
    { id: "temp", name: "Temperature", ch: 0, unit: "°C", conv: v => v - 273.15, scale: "temp", auto: true, d: 1, diffMin: .2 },
    { id: "wind", name: "Wind", ch: "wind", unit: "m/s", scale: "wind", lo: 0, hi: 14, d: 1, diffMin: .3 },
    { id: "pressure", name: "Pressure", ch: 4, unit: "hPa", conv: v => v / 100, scale: "pressure", auto: true, d: 1, diffMin: .2 },
    { id: "moisture", name: "Moisture", ch: 5, unit: "kg/m²", scale: "moisture", lo: 0, hi: 70, d: 1, diffMin: .5 },
  ],
  impact: [
    { id: "soil", name: "Soil moisture", map: "soil", daily: true, unit: "% full", conv: v => v * 100, scale: "soil", lo: 0, hi: 80, d: 0, diffMin: 2 },
    { id: "stress", name: "Crop water stress", map: "stress", unit: "index", scale: "stress", lo: 0, hi: 1, d: 2, diffMin: .05 },
    { id: "category", name: "Rain vs normal", map: "category", unit: "IMD category", cats: true, d: 0, diffMin: 1 },
    { id: "heat", name: "Heat-stress days", map: "heat_days", unit: "days", scale: "heat", lo: 0, hiSteps: true, d: 0, diffMin: 1 },
    { id: "flood", name: "Flood risk", map: "flood", unit: "", scale: "flood", lo: 0, hi: 1, d: 0, diffMin: 1, bool: true },
  ],
  confidence: [
    { id: "rainchance", name: "Chance of heavy rain", ens: "rain_chance", unit: "%", scale: "chance", lo: 0, hi: 100, d: 0 },
    { id: "heatchance", name: "Chance of heat stress", ens: "heat_chance", unit: "%", scale: "heatchance", lo: 0, hi: 100, d: 0 },
    { id: "spread", name: "Temperature spread", ens: "t_spread", unit: "°C", scale: "spread", lo: 0, hiAuto: true, d: 2 },
  ],
  validation: [{ id: "rain", name: "Rain", ch: 1, unit: "mm/day", scale: "rain", lo: 0, hi: 40, gamma: .55, d: 1 }],
  trace: [
    { id: "all", name: "All", tr: "all" }, { id: "t-rain", name: "Rain", tr: 1 }, { id: "t-temp", name: "Temperature", tr: 0 },
    { id: "t-moist", name: "Moisture", tr: 5 }, { id: "t-pres", name: "Pressure", tr: 4 },
    { id: "t-u", name: "Wind E–W", tr: 2 }, { id: "t-v", name: "Wind N–S", tr: 3 },
  ],
};
// Trace: the six variables, how to show a target of each, and how to name a rise in each as a cause.
const TV = [
  { name: "Temperature", unit: "°C", conv: v => v - 273.15, delta: v => v, d: 1, up: "warmer" },
  { name: "Rain", unit: "mm/day", conv: v => v, delta: v => v, d: 1, up: "wetter" },
  { name: "Wind, east–west", unit: "m/s", conv: v => v, delta: v => v, d: 1, up: "more westerly" },
  { name: "Wind, north–south", unit: "m/s", conv: v => v, delta: v => v, d: 1, up: "more southerly" },
  { name: "Pressure", unit: "hPa", conv: v => v / 100, delta: v => v / 100, d: 1, up: "higher pressure" },
  { name: "Moisture", unit: "kg/m²", conv: v => v, delta: v => v, d: 1, up: "moister" },
];
const sig = v => { const a = Math.abs(v); return a >= 10 ? fmt(v, 0) : a >= 1 ? fmt(v, 1) : a >= .1 ? fmt(v, 2) : fmt(v, 3); };
// Design your own: variables that can be changed together, with the largest sensible change for each (the simulator's
// starting state saturates beyond about 6 typical departures, so a bigger change would do nothing more).
const CVARS = [
  { id: "t2m", name: "Temperature", unit: "°C", max: 10, step: 0.5 },
  { id: "tcwv", name: "Moisture", unit: "kg/m²", max: 15, step: 1 },
  { id: "msl", name: "Pressure", unit: "hPa", max: 10, step: 0.5 },
  { id: "u10", name: "Wind, east–west", unit: "m/s", max: 8, step: 0.5 },
  { id: "v10", name: "Wind, north–south", unit: "m/s", max: 8, step: 0.5 },
  { id: "tp", name: "Rain", unit: "mm/day", max: 30, step: 1 },
];
function customReady() {                 // Run scenario needs at least one ticked, non-zero change
  if (S.shock !== "custom") return;
  const any = CVARS.some(v => S.custom.on[v.id] && S.custom.amount[v.id]);
  $("#run").disabled = !any; $("#run").title = any ? "" : "Tick a variable and give it a non-zero change";
}
const sgnSig = v => (v > 0 ? "+" : v < 0 ? "−" : "±") + sig(Math.abs(v));

// ---- state --------------------------------------------------------------------------------------------------
const S = { mode: "simulate", caseId: 0, steps: 10, shock: null, strength: 1,
  custom: { lat: 20, lon: 86, radius: 3, on: { t2m: true }, amount: { t2m: 3, tcwv: 5, msl: -3, u10: -3, v10: 2, tp: 10 } }, data: null, ens: null, phys: null,
  layer: { simulate: "rain", impact: "soil", confidence: "rainchance", validation: "rain", trace: "all" }, view: "normal",
  t: 3, playing: false, selTest: null, selState: null, lims: {},
  tsel: { lat: null, lon: null, radius: 1, var: 1, size: 0.5 }, trace: null, traceCheck: null };
let stage, tour;

// ---- boot -----------------------------------------------------------------------------------------------------
async function boot() {
  let meta;
  try { meta = await api("/api/meta"); } catch (e) { $("#status").className = "status bad"; $("#status b").textContent = "App offline"; return; }
  meta.landArr = f32(meta.land); S.meta = meta;
  setStatus(meta.server.ok, meta.server.ok ? `Live · ${meta.server.model?.replace("MonsoonVerse-", "") || "model"}` : "Simulator offline");
  stage = new MapStage($("#map-wrap"), meta);
  buildCases(); buildPresets(); buildLayers(); wireControls(); wireMap(); wireTimeline();
  app.classList.remove("booting"); setMode("simulate", true);
  if (!meta.server.ok) { showEmpty(`<b>The simulator isn't reachable.</b>Start it with <code>python serve.py --port 8000</code>, then reload.`); return; }
  await runNormal();
  let seen = false; try { seen = localStorage.getItem("mv-tour") === "done"; } catch {}
  if (!seen) setTimeout(() => tour.start(), 700);
}
function setStatus(ok, text) { const s = $("#status"); s.className = "status " + (ok ? "ok" : "bad"); s.querySelector("b").textContent = text; }
function showEmpty(html, dim = false) { const e = $("#empty"); e.innerHTML = `<div>${html}</div>`; e.hidden = !html; e.classList.toggle("dim", !!html && dim); }

// ---- left rail ------------------------------------------------------------------------------------------------
function buildCases() {
  const years = [...new Set(S.meta.cases.map(c => c.date.slice(-4)))];
  const cur = S.meta.cases[S.caseId].date.slice(-4);
  const list = S.meta.cases.filter(c => c.date.slice(-4) === cur);
  $("#cases").innerHTML = `<div class="years" role="tablist">${years.map(y => `<button data-y="${y}" aria-selected="${y === cur}">${y}</button>`).join("")}</div>` +
    list.map(c => `<button class="case" role="option" data-id="${c.id}" aria-selected="${c.id === S.caseId}">
    <b>${esc(c.kind)}</b><time>${esc(c.date.slice(0, -5))}</time>${c.id === S.caseId ? `<span>${esc(c.note)}</span>` : ""}</button>`).join("");
  $$("#cases .case").forEach(b => b.onclick = () => { S.caseId = +b.dataset.id; buildCases(); scenarioChanged(); });
  $$("#cases .years button").forEach(b => b.onclick = () => {
    const kind = S.meta.cases[S.caseId].kind, alt = S.meta.cases.find(c => c.date.endsWith(b.dataset.y) && c.kind === kind) || S.meta.cases.find(c => c.date.endsWith(b.dataset.y));
    S.caseId = alt.id; buildCases(); scenarioChanged(); });
}
const ICONS = {
  monsoon_stall: '<path d="M3 8h11a3 3 0 1 0-3-3"/><path d="M3 12h15a3 3 0 1 1-3 3"/><path d="M3 16h6"/>',
  warm_ocean: '<path d="M12 3v9"/><circle cx="12" cy="14" r="3"/><path d="M2 20c2-1.5 4-1.5 6 0s4 1.5 6 0 4-1.5 6 0"/>',
  heat_dome: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5"/>',
  moisture_surge: '<path d="M12 3c3 4 6 7 6 10a6 6 0 0 1-12 0c0-3 3-6 6-10z"/>',
  depression: '<path d="M12 12m-2 0a2 2 0 1 0 4 0a4 4 0 1 0-8 0a6 6 0 1 0 12 0a8 8 0 0 0-8-8"/>',
  custom: '<circle cx="12" cy="12" r="8"/><path d="M12 8v8M8 12h8"/>',
};
function buildPresets() {
  const list = [...S.meta.presets, { id: "custom", name: "Design your own", detail: "Click the map to place it" }];
  $("#presets").innerHTML = list.map(p => `<button class="preset" data-id="${p.id}" aria-pressed="false">
    ${p.benchmark ? '<span class="tag">Benchmark</span>' : ""}<svg viewBox="0 0 24 24">${ICONS[p.id] || ""}</svg>
    <b>${esc(p.name)}</b><small>${esc(p.detail)}</small></button>`).join("");
  $$("#presets .preset").forEach(b => b.onclick = () => selectShock(S.shock === b.dataset.id ? null : b.dataset.id));
}
function selectShock(id) {
  S.shock = id;
  $$("#presets .preset").forEach(x => x.setAttribute("aria-pressed", x.dataset.id === id));
  $("#custom").hidden = id !== "custom"; $("#strength-wrap").hidden = !id || id === "custom";
  $("#clear-shock").hidden = !id; $("#run").disabled = !id; customReady();
  $("#map-wrap").classList.toggle("placing", id === "custom");
  const p = S.meta.presets.find(p => p.id === id);
  if (p && S.mode === "simulate") setLayer(p.layer === "pressure" ? "pressure" : p.layer);
  drawMarks();
}
function shockSpec() {
  if (!S.shock) return null;
  if (S.shock === "custom") { const c = S.custom;
    const changes = CVARS.filter(v => c.on[v.id] && c.amount[v.id]).map(v => ({ var: v.id, amount: c.amount[v.id] * (v.id === "msl" ? 100 : 1) }));
    return { custom: { lat: c.lat, lon: c.lon, radius: c.radius, changes } }; }
  return { preset: S.shock, strength: S.strength };
}
function drawMarks() {
  const m = [];
  if (S.mode === "validation" && S.selTest) {
    const t = S.meta.tests.find(t => t.id === S.selTest);
    if (t?.region) m.push({ box: t.region, cls: "test-box" });
    const p = S.meta.presets.find(p => p.id === t?.shock);
    if (p) m.push(p.box ? { box: p.box, cls: "shock" } : { circle: p.circle, cls: "shock" });
  } else if (S.mode === "trace") {
    const T = S.tsel;
    if (T.lat != null) m.push({ circle: [T.lat, T.lon, T.radius + .5], cls: "target", ring: true, ringCls: "trace" });
    if (S.trace && S.trace.cells_per_day) {
      const k = traceDay(), r = S.trace.cells_per_day * (k + 1), is = S.trace.cells.map(c => c[0]), js = S.trace.cells.map(c => c[1]);
      const la0 = Math.max(0, Math.min(...is) - r), la1 = Math.min(31, Math.max(...is) + r), lo0 = Math.max(0, Math.min(...js) - r), lo1 = Math.min(35, Math.max(...js) + r);
      m.push({ box: [6.5 + la0, 6.5 + la1, 65.5 + lo0, 65.5 + lo1], cls: "reach", text: `Reachable by day ${k + 1}` });
    }
  } else if (S.mode === "simulate" || S.mode === "impact") {
    const p = S.meta.presets.find(p => p.id === S.shock);
    if (p) m.push(p.box ? { box: p.box, cls: "shock" } : { circle: p.circle, cls: "shock", ring: true });
    if (S.shock === "custom") m.push({ circle: [S.custom.lat, S.custom.lon, S.custom.radius], cls: "shock", ring: true });
  }
  stage.setMarks(m);
}
function wireControls() {
  const steps = $("#steps"); rangeFill(steps);
  steps.oninput = () => { $("#steps-out").textContent = steps.value + " days"; rangeFill(steps); };
  steps.onchange = () => { S.steps = +steps.value; scenarioChanged(); };
  const st = $("#strength"); st.classList.add("amber"); rangeFill(st);
  st.oninput = () => { S.strength = +st.value; $("#strength-out").textContent = Math.round(st.value * 100) + "%"; rangeFill(st); };
  const rad = $("#c-rad");
  $("#c-vars").innerHTML = CVARS.map(v => `<div class="c-var" data-v="${v.id}">
      <label class="c-on"><input type="checkbox" ${S.custom.on[v.id] ? "checked" : ""}><span>${v.name}</span></label>
      <output></output>
      <input type="range" min="${-v.max}" max="${v.max}" step="${v.step}" value="${S.custom.amount[v.id]}" aria-label="${v.name} change"></div>`).join("");
  const upd = () => {
    S.custom.radius = +rad.value;
    for (const row of $$("#c-vars .c-var")) {
      const v = CVARS.find(x => x.id === row.dataset.v), on = row.querySelector("input[type=checkbox]").checked, r = row.querySelector("input[type=range]");
      S.custom.on[v.id] = on; S.custom.amount[v.id] = +r.value; r.disabled = !on; row.classList.toggle("off", !on);
      row.querySelector("output").textContent = `${sgn(+r.value, v.step < 1 ? 1 : 0)} ${v.unit}`; rangeFill(r);
    }
    $("#c-rad-out").textContent = `${(+rad.value).toFixed(1)}° (≈${Math.round(rad.value * 110)} km)`;
    rangeFill(rad); drawMarks(); customReady();
  };
  $$("#c-vars input").forEach(e => { if (e.type === "range") e.classList.add("amber"); e.oninput = upd; e.onchange = upd; });
  rad.classList.add("amber"); rad.oninput = upd; upd();
  $("#clear-shock").onclick = () => { selectShock(null); S.data && (delete S.data.whatif, S.data.worlds.whatif = undefined); setView("normal"); refreshAll(); };
  $("#run").onclick = runWhatIf;
  for (const id of ["members", "amp"]) { const e = $("#" + id); rangeFill(e); e.oninput = () => { $(`#${id}-out`).textContent = id === "amp" ? (+e.value).toFixed(2) : e.value; rangeFill(e); }; }
  $("#run-ens").onclick = runEnsemble; $("#run-phys").onclick = runPhysics;
  const trad = $("#t-rad"), tsize = $("#t-size"), tvar = $("#t-var");
  [trad, tsize].forEach(e => { e.classList.add("trace"); rangeFill(e); });
  const radTxt = ["One square, ≈110 km", "Small area, ≈330 km", "Wide area, ≈550 km"];
  trad.oninput = () => { S.tsel.radius = +trad.value; $("#t-rad-out").textContent = radTxt[+trad.value]; rangeFill(trad); drawMarks(); };
  trad.onchange = () => S.trace && runTrace();
  tvar.onchange = () => { S.tsel.var = +tvar.value; S.tsel.lat != null && runTrace(); };
  tsize.oninput = () => { S.tsel.size = +tsize.value; $("#t-size-out").textContent = `${(+tsize.value).toFixed(2).replace(/0$/, "")}× a typical day`; rangeFill(tsize); };
  tsize.onchange = () => S.trace && runTrace(true);
  $("#run-trace").onclick = () => runTrace();
  $("#t-more").onclick = () => runPush(1); $("#t-less").onclick = () => runPush(-1);
  $$(".modes button").forEach(b => b.onclick = () => setMode(b.dataset.mode));
  $$("#views button").forEach(b => b.onclick = () => !b.disabled && setView(b.dataset.view));
  $("#flow-toggle").onchange = e => { stage.flowOn = e.target.checked; };
  $("#tour-btn").onclick = () => tour.start();
}

// ---- runs ------------------------------------------------------------------------------------------------------
function decode(d) {
  d.init = f32(d.init); d.normal = f32(d.normal); d.clim = f32(d.climatology);
  if (d.whatif) { d.whatif = f32(d.whatif); d.delta = f32(d.delta); }
  for (const w of Object.values(d.worlds)) for (const k in w.maps) w.maps[k] = f32(w.maps[k]);
  return d;
}
async function runNormal(withShock = false) {
  const btn = $("#run");
  try {
    if (withShock) busy(btn, true);
    const d = decode(await api("/api/run", { case: S.caseId, steps: S.steps, shock: withShock ? shockSpec() : null }));
    S.data = d; S.lims = {}; S.ens = null; S.phys = null;
    setStatus(true, `Live · ${S.meta.server.model?.replace("MonsoonVerse-", "")} · ${(d.whatif_ms ?? d.normal_ms).toFixed(0)} ms`);
    showEmpty("");
    if (S.t > d.steps + 2) S.t = d.steps + 2;
    refreshAll();
    return d;
  } catch (e) { toast(e.message, true); setStatus(false, "Simulator error"); }
  finally { busy(btn, false); btn.disabled = !S.shock; }
}
async function runWhatIf() {
  const d = await runNormal(true);
  if (!d?.whatif) return;
  setView(S.mode === "impact" ? "swipe" : "diff");
  S.t = 3; animateTo(Math.min(d.steps + 2, 5));
  toast(`Scenario ready: ${d.shock_name}, ${(d.whatif_ms).toFixed(0)} ms on the server`);
}
function scenarioChanged() {
  S.selState = null; S.trace = null; S.traceCheck = null; $("#push-block").hidden = true;
  runNormal(!!(S.data?.whatif && S.shock)).then(() => { if (S.mode === "trace" && S.tsel.lat != null) runTrace(); });
}
// ---- trace the source ------------------------------------------------------------------------------------------
const traceDay = () => clamp(Math.round(S.t) - 3, 0, (S.trace?.steps || S.data?.steps || 10) - 1);
function targetSeries(arr) {             // mean of the traced variable over the target squares, for each forecast day
  const T = S.trace, v = T.var, out = [];
  for (let k = 0; k < S.data.steps; k++) { const f = slice(arr, k, v); let s = 0; for (const [i, j] of T.cells) s += f[i * 36 + j]; out.push(TV[v].conv(s / T.cells.length)); }
  return out;
}
async function runTrace(quiet) {
  const T = S.tsel; if (T.lat == null) return;
  const b = $("#run-trace"); busy(b, true);
  try {
    const r = await api("/api/trace", { case: S.caseId, steps: S.steps, var: T.var, lat: T.lat, lon: T.lon, radius: T.radius, size: T.size });
    r.infl = f32(r.influence); delete r.influence; S.lims = {}; S._mk = null;
    const keep = S.traceCheck && S.trace && S.trace.var === r.var && S.trace.place === r.place && S.trace.cells.length === r.cells.length;
    S.trace = r; if (!keep) S.traceCheck = null;
    $("#t-where").textContent = `${TV[r.var].name} near ${r.place}`;
    const pres = r.var === 4; $("#t-more span").textContent = pres ? "Higher" : "More"; $("#t-less span").textContent = pres ? "Lower" : "Less";
    $("#push-block").hidden = false;
    if (!quiet && Math.round(S.t) <= 3) animateTo(3 + Math.min(4, r.steps - 1));
    refreshAll();
    if (!quiet) toast(`Traced ${r.steps} days back to today in ${(r.server_ms / 1000).toFixed(1)} s`);
  } catch (e) { toast(e.message, true); } finally { busy(b, false); b.disabled = S.tsel.lat == null; }
}
async function runPush(sign) {
  if (!S.trace) return;
  const T = S.tsel, k = traceDay(), btn = $(sign > 0 ? "#t-more" : "#t-less"); busy(btn, true);
  try {
    const d = decode(await api("/api/run", { case: S.caseId, steps: S.steps,
      shock: { trace: { var: T.var, lat: T.lat, lon: T.lon, radius: T.radius, day: k + 1, sign, size: T.size } } }));
    S.data = d; S.lims = {}; S.ens = null; S.phys = null; S.shock = null;
    $$("#presets .preset").forEach(x => x.setAttribute("aria-pressed", false)); $("#clear-shock").hidden = false;
    const base = targetSeries(d.normal)[k], alt = targetSeries(d.whatif)[k];
    S.traceCheck = { day: k, sign, predicted: sign * TV[S.trace.var].delta(S.trace.days[k].predicted), simulated: alt - base, name: d.shock_name };
    refreshAll();
    toast(`${d.shock_name}: simulated in ${d.whatif_ms.toFixed(0)} ms. Open Simulate to see it unfold.`);
  } catch (e) { toast(e.message, true); } finally { busy(btn, false); }
}
async function runEnsemble() {
  const b = $("#run-ens"); busy(b, true);
  try {
    const e = await api("/api/ensemble", { case: S.caseId, steps: S.steps, members: +$("#members").value, amp: +$("#amp").value });
    for (const k of ["rain_chance", "heat_chance", "t_spread"]) e[k] = f32(e[k]);
    S.ens = e; S.lims = {}; refreshAll(); toast(`${e.members} simulations in ${(e.ms / 1000).toFixed(1)} s`);
  } catch (err) { toast(err.message, true); } finally { busy(b, false); }
}
async function runPhysics() {
  const b = $("#run-phys"); busy(b, true);
  S.phys = { pending: true }; renderReadout();
  try { S.phys = await api("/api/physics", { case: S.caseId }); S.selTest = S.phys.results.find(r => !r.passed)?.id || S.phys.results[0].id; drawMarks(); renderReadout(); }
  catch (err) { S.phys = null; toast(err.message, true); renderReadout(); } finally { busy(b, false); }
}

// ---- mode, layer, view ----------------------------------------------------------------------------------------
function setMode(m, quiet) {
  S.mode = m; app.dataset.mode = m;
  $$(".modes button").forEach(b => b.setAttribute("aria-selected", b.dataset.mode === m));
  const cur = $(`.modes button[data-mode="${m}"]`), ink = $(".mode-ink");
  ink.style.left = cur.offsetLeft + 8 + "px"; ink.style.width = cur.offsetWidth - 16 + "px";
  buildLayers();
  if (m === "confidence" || m === "validation" || m === "trace") setView("normal");
  else if (S.data?.whatif && S.view === "normal") setView(m === "impact" ? "swipe" : "diff");
  drawMarks(); if (!quiet) refreshAll();
}
function buildLayers() {
  const L = LAYERS[S.mode];
  $("#layers").innerHTML = L.map(l => `<button role="radio" data-layer="${l.id}" aria-checked="${S.layer[S.mode] === l.id}">${l.name}</button>`).join("");
  $$("#layers button").forEach(b => b.onclick = () => setLayer(b.dataset.layer));
}
function setLayer(id) { S.layer[S.mode] = id; $$("#layers button").forEach(b => b.setAttribute("aria-checked", b.dataset.layer === id)); renderMap(); renderLegend(); }
function setView(v) {
  S.view = v; $$("#views button").forEach(b => b.setAttribute("aria-checked", b.dataset.view === v));
  $("#swipe").hidden = v !== "swipe"; stage.swipe = .5; placeSwipe(); renderMap(); renderLegend();
}
function updateViewButtons() {
  const has = !!S.data?.whatif && (S.mode === "simulate" || S.mode === "impact");
  $("#views").hidden = S.mode === "confidence" || S.mode === "validation" || S.mode === "trace";
  $$("#views button").forEach(b => b.disabled = b.dataset.view !== "normal" && !has);
  if (!has && S.view !== "normal") setView("normal");
}

// ---- field extraction ---------------------------------------------------------------------------------------
const nDays = () => (S.data ? S.data.steps + 3 : 13);
function rawFrame(layer, world, d) {           // d: timeline index (0..2 observed, 3.. forecast)
  const D = S.data;
  if (layer.tr !== undefined) {
    const T = S.trace; if (!T) return null;
    const k = clamp(d - 3, 0, T.steps - 1);
    if (layer.tr !== "all") { const a = slice(T.infl, k, layer.tr), o = new Float32Array(N), c = TV[T.var].delta; for (let i = 0; i < N; i++) o[i] = c(a[i]); return o; }
    const o = new Float32Array(N), c = TV[T.var].delta;
    for (let ch = 0; ch < 6; ch++) { const a = slice(T.infl, k, ch); for (let i = 0; i < N; i++) o[i] += Math.abs(c(a[i])); }
    return o;
  }
  if (layer.ens) { const e = S.ens; if (!e) return null; const k = clamp(d - 3, 0, D.steps - 1); return e[layer.ens].subarray(k * N, (k + 1) * N); }
  if (layer.map) { const w = D.worlds[world] || D.worlds.normal, m = w.maps[layer.map], k = clamp(d - 3, 0, D.steps - 1);
    const a = layer.daily ? m.subarray(k * N, (k + 1) * N) : m, o = new Float32Array(N), cs = S.meta.geo.cell_state;
    for (let i = 0; i < N; i++) { const v = cs[Math.floor(i / 36)][i % 36] ? a[i] : -9999; o[i] = v > -9000 && layer.conv ? layer.conv(v) : v; }
    return o; }
  const src = d < 3 ? [D.init, d] : [world === "whatif" && D.whatif ? D.whatif : D.normal, d - 3];
  if (layer.ch === "wind") { const u = slice(src[0], src[1], 2), v = slice(src[0], src[1], 3), o = new Float32Array(N);
    for (let i = 0; i < N; i++) o[i] = Math.hypot(u[i], v[i]); return o; }
  const a = slice(src[0], src[1], layer.ch);
  if (!layer.conv) return a;
  const o = new Float32Array(N); for (let i = 0; i < N; i++) o[i] = a[i] > -9000 ? layer.conv(a[i]) : a[i]; return o;
}
function frame(layer, world, t) {
  const d0 = Math.floor(t), d1 = Math.min(nDays() - 1, d0 + 1), a = rawFrame(layer, world, d0);
  if (!a) return null;
  const k = t - d0; if (k < .01 || layer.cats || layer.bool || !layer.daily && layer.map) return a;
  const b = rawFrame(layer, world, d1), o = new Float32Array(N);
  for (let i = 0; i < N; i++) o[i] = a[i] > -9000 && b[i] > -9000 ? a[i] + (b[i] - a[i]) * k : a[i];
  return o;
}
function limits(layer) {
  const key = S.mode + layer.id;
  if (S.lims[key]) return S.lims[key];
  const D = S.data, frames = [];
  const days = layer.map && !layer.daily ? [3] : [...Array(nDays()).keys()];
  for (const d of days) { const f = rawFrame(layer, "normal", d); if (f) frames.push(f); if (D?.whatif) { const g = rawFrame(layer, "whatif", d); g && frames.push(g); } }
  let lo = layer.lo ?? percentile(frames, .01), hi = layer.hi ?? percentile(frames, .99);
  if (layer.hiSteps) hi = Math.max(1, D.steps); if (layer.hiAuto) hi = Math.max(.1, percentile(frames, .99));
  let dl = layer.diffMin || 1;
  if (D?.whatif && !layer.ens) { const ds = []; for (const d of days) { if (d < 3 && !layer.map) continue;
      const a = rawFrame(layer, "normal", d), b = rawFrame(layer, "whatif", d), o = new Float32Array(N);
      for (let i = 0; i < N; i++) o[i] = Math.abs(b[i] - a[i]); ds.push(o); }
    dl = Math.max(layer.diffMin || 0, percentile(ds, .995)); }
  return (S.lims[key] = { lo, hi, dl });
}
const curLayer = () => LAYERS[S.mode].find(l => l.id === S.layer[S.mode]) || LAYERS[S.mode][0];

// ---- render ---------------------------------------------------------------------------------------------------
function renderMap() {
  if (!S.data || !stage) return;
  const t = S.t;
  if (S.mode === "trace") { renderTraceMap(t); return; }
  const L = curLayer(), lim = limits(L);
  if (L.ens && !S.ens) {                // no ensemble yet: show the baseline rain behind a dimmed box
    const r = LAYERS.simulate.find(l => l.id === "rain"), rl = limits(r);
    stage.setField({ a: frame(r, "normal", t), scale: SCALES[r.scale], lo: rl.lo, hi: rl.hi, gamma: r.gamma, lutArr: null }); stage.setWind(null);
    showEmpty(`<b>No ensemble yet.</b>Press <em>Run ensemble</em> on the left to see how sure the forecast is.`, true); timeChrome(t, L); return; }
  showEmpty("");
  let spec;
  const base = { scale: SCALES[L.scale] || SCALES.rain, lo: lim.lo, hi: lim.hi, gamma: L.gamma, cats: L.cats ? IMD.colors : null };
  if (S.view === "diff") {
    const a = frame(L, "normal", t), b = frame(L, "whatif", t), o = new Float32Array(N);
    for (let i = 0; i < N; i++) o[i] = a[i] > -9000 && b[i] > -9000 ? b[i] - a[i] : -9999;
    spec = { a: o, scale: SCALES.diff, lo: -lim.dl, hi: lim.dl, seaAlpha: 230 };
  } else if (S.view === "swipe") spec = { ...base, a: frame(L, "normal", t), b: frame(L, "whatif", t) };
  else spec = { ...base, a: frame(L, S.view === "whatif" ? "whatif" : "normal", t) };
  spec.lutArr = null; stage.setField(spec);
  // wind particles follow the world being shown
  if (S.mode === "simulate" || S.mode === "validation") {
    const w = S.view === "whatif" ? "whatif" : "normal", u = frame({ ch: 2 }, w, t), v = frame({ ch: 3 }, w, t);
    stage.setWind(u, v);
  } else stage.setWind(null);
  timeChrome(t, L);
}
function traceScale(L, k) {             // per-day, per-layer scale (the shares in the readout compare the variables)
  const key = `tr${k}${L.id}`;
  if (S.lims[key]) return S.lims[key];
  let m = 0; const f = rawFrame(L, "normal", k + 3);
  for (const v of f) m = Math.max(m, Math.abs(v));
  return (S.lims[key] = Math.max(m, 1e-9));
}
function renderTraceMap(t) {
  const L = curLayer();
  if (!S.trace) {                       // before a trace: show the baseline field of the variable to trace
    const v = S.tsel.var, base = LAYERS.simulate.find(l => l.ch === v) || LAYERS.simulate.find(l => l.id === (v === 2 || v === 3 ? "wind" : "rain"));
    const lim = limits(base);
    stage.setField({ a: frame(base, "normal", t), scale: SCALES[base.scale], lo: lim.lo, hi: lim.hi, gamma: base.gamma, lutArr: null });
    stage.setWind(frame({ ch: 2 }, "normal", t), frame({ ch: 3 }, "normal", t));
    showEmpty(""); timeChrome(t, base); return;
  }
  showEmpty("");
  const k = clamp(Math.round(t) - 3, 0, S.trace.steps - 1), hi = traceScale(L, k);
  const a = frame(L, "normal", Math.max(3, t));
  stage.setField(L.tr === "all" ? { a, scale: SCALES.influence, lo: 0, hi, gamma: .5, seaAlpha: 235, lutArr: null }
                                : { a, scale: SCALES.diff, lo: -hi, hi, seaAlpha: 235, lutArr: null });
  stage.setWind(frame({ ch: 2 }, "normal", Math.max(3, t)), frame({ ch: 3 }, "normal", Math.max(3, t)));
  timeChrome(t, L);
  if (S._mk !== k) { S._mk = k; drawMarks(); renderLegend(); }
}
function timeChrome(t, L) {
  const di = Math.round(t), lbl = S.data.dates[di];
  if (S.mode === "trace" && S.trace) {
    const k = clamp(di - 3, 0, S.trace.steps - 1);
    $("#day-badge b").textContent = `Target: day ${k + 1}`; $("#day-badge span").textContent = `${S.data.dates[k + 3]} · traced back to today`;
  } else {
  $("#day-badge b").textContent = di < 3 ? (di === 2 ? "Today (observed)" : `Observed, day ${di - 2}`) : `Day ${di - 2}`;
  $("#day-badge span").textContent = (L.map && !L.daily) ? `whole ${S.data.steps}-day period` : lbl;
  }
  $("#tl-day").textContent = di < 3 ? "Observed" : `Day ${di - 2}`; $("#tl-date").textContent = lbl;
  $$("#bars .day").forEach((e, k) => e.classList.toggle("cur", k === di));
  $("#playhead").style.left = `calc(${(t + .5) / nDays() * 100}% - 1px)`;
  renderCursor();
  if ((S.mode === "confidence" || S.mode === "trace") && S._rk !== di) { S._rk = di; renderReadout(); }
}
function renderLegend() {
  if (!S.data) return;
  const el = $("#legend");
  if (S.mode === "trace") { renderTraceLegend(el); return; }
  const L = curLayer(), lim = limits(L);
  if (L.cats && S.view !== "diff") { el.className = "legend cats";
    el.innerHTML = `<div class="lt"><span><b>${L.name}</b> over the period</span></div><div class="bar">${IMD.colors.map(c => `<i style="background:${c}"></i>`).join("")}</div>
      <div class="ticks">${IMD.names.map(n => `<span>${n}</span>`).join("")}</div>`; return; }
  el.className = "legend";
  if (S.view === "diff") {
    el.innerHTML = `<div class="lt"><span><b>Change</b>, scenario minus baseline</span><span>${L.unit}</span></div><div class="bar" style="background:${gradientCss(SCALES.diff)}"></div>
      <div class="ticks"><span>${sgn(-lim.dl, L.d)} less</span><span>no change</span><span>${sgn(lim.dl, L.d)} more</span></div>`; return; }
  const mid = L.gamma ? lim.lo + (lim.hi - lim.lo) * Math.pow(.5, 1 / L.gamma) : (lim.lo + lim.hi) / 2;
  el.innerHTML = `<div class="lt"><span><b>${L.name}</b>${S.view === "swipe" ? " · baseline | scenario" : ""}</span><span>${L.unit}</span></div>
    <div class="bar" style="background:${gradientCss(SCALES[L.scale])}"></div>
    <div class="ticks"><span>${fmt(lim.lo, L.d)}</span><span>${fmt(mid, L.d)}</span><span>${fmt(lim.hi, L.d)}${L.id === "rain" ? "+" : ""}</span></div>`;
}
function renderTraceLegend(el) {
  el.className = "legend";
  if (!S.trace) { el.innerHTML = `<div class="lt"><span><b>Pick a place</b> on the map to trace</span></div>`; return; }
  const L = curLayer(), T = S.trace, k = traceDay(), hi = traceScale(L, k), u = TV[T.var].unit, tgt = `${TV[T.var].name.toLowerCase()} near ${esc(T.place)}, day ${k + 1}`;
  if (L.tr === "all") {
    el.innerHTML = `<div class="lt"><span><b>Influence</b> on ${tgt}: how much a typical change in each square moves it</span><span>${u}</span></div>
      <div class="bar" style="background:${gradientCss(SCALES.influence)}"></div><div class="ticks"><span>none</span><span></span><span>${sig(hi)} strongest</span></div>`;
    return;
  }
  const up = TV[L.tr].up;
  el.innerHTML = `<div class="lt"><span><b>${TV[L.tr].name}</b>: effect on ${tgt} of making each square ${up}</span><span>${u}</span></div>
    <div class="bar" style="background:${gradientCss(SCALES.diff)}"></div><div class="ticks"><span>${sgnSig(-hi)} lowers it</span><span>no effect</span><span>${sgnSig(hi)} raises it</span></div>`;
}
function refreshAll() {
  updateViewButtons(); buildBars(); renderMap(); renderLegend(); renderReadout(); drawMarks();
}

// ---- map interaction ------------------------------------------------------------------------------------------
function wireMap() {
  const wrap = $("#map-wrap"), tip = $("#tip");
  wrap.addEventListener("mousemove", e => {
    if (!S.data) return;
    const r = wrap.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const [lon, lat] = stage.lonlat(x, y), c = stage.cell(lon, lat);
    if (!c) { tip.hidden = true; return; }
    const [i, j] = c, k = i * 36 + j, L = curLayer(), state = S.meta.geo.cell_state[i][j];
    if (S.mode === "trace") {
      const T = S.trace, head = `<h4>${state || (S.meta.landArr[k] > .5 ? "Land" : "Sea")} <span style="color:var(--muted);font-weight:500">${lat.toFixed(1)}°N ${lon.toFixed(1)}°E</span></h4>`;
      if (!T) tip.innerHTML = head + `<div class="tr"><span>Click to trace ${TV[S.tsel.var].name.toLowerCase()} here</span></div>`;
      else {
        const day = traceDay(), rows = [0, 1, 2, 3, 4, 5].map(ch => [ch, TV[T.var].delta(slice(T.infl, day, ch)[k])]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 3);
        tip.innerHTML = head + `<div class="tr"><span style="color:var(--muted)">A typical rise here changes the target by</span></div>` +
          rows.map(([ch, v]) => `<div class="tr"><span>${TV[ch].name}</span><b>${Math.abs(v) < 1e-6 ? "0" : sgnSig(v)} ${TV[T.var].unit}</b></div>`).join("");
      }
      tip.hidden = false;
      const tx = x + 16 + tip.offsetWidth > r.width ? x - tip.offsetWidth - 12 : x + 16;
      tip.style.left = tx + "px"; tip.style.top = clamp(y - 10, 0, r.height - tip.offsetHeight) + "px";
      return;
    }
    const val = w => { const f = frame(L, w, S.t); if (!f || !(f[k] > -9000)) return "–"; return L.cats ? IMD.names[Math.round(f[k])] : L.bool ? (f[k] > .5 ? "yes" : "no") : `${fmt(f[k], L.d)} ${L.unit}`; };
    let rows = `<div class="tr"><span>${S.data.whatif && S.mode !== "confidence" && S.mode !== "validation" ? "Baseline" : L.name}</span><b>${val("normal")}</b></div>`;
    if (S.data.whatif && (S.mode === "simulate" || S.mode === "impact")) {
      const a = frame(L, "normal", S.t)[k], b = frame(L, "whatif", S.t)[k];
      rows += `<div class="tr a"><span>Scenario</span><b>${val("whatif")}</b></div>`;
      if (!L.cats && !L.bool && a > -9000) rows += `<div class="tr"><span>Change</span><b>${sgn(b - a, L.d)} ${L.unit}</b></div>`;
    }
    tip.innerHTML = `<h4>${state || (S.meta.landArr[k] > .5 ? "Land" : "Sea")} <span style="color:var(--muted);font-weight:500">${lat.toFixed(1)}°N ${lon.toFixed(1)}°E</span></h4>${rows}`;
    tip.hidden = false;
    const tx = x + 16 + tip.offsetWidth > r.width ? x - tip.offsetWidth - 12 : x + 16;
    tip.style.left = tx + "px"; tip.style.top = clamp(y - 10, 0, r.height - tip.offsetHeight) + "px";
  });
  wrap.addEventListener("mouseleave", () => tip.hidden = true);
  wrap.addEventListener("click", e => {
    if (S.mode === "trace") {
      const r = wrap.getBoundingClientRect(), [lon, lat] = stage.lonlat(e.clientX - r.left, e.clientY - r.top), c = stage.cell(lon, lat);
      if (!c) return;
      S.tsel.lat = 6.5 + c[0]; S.tsel.lon = 65.5 + c[1]; S.traceCheck = null; $("#run-trace").disabled = false; drawMarks(); runTrace();
      return;
    }
    if (S.shock !== "custom" || S.mode !== "simulate") return;
    const r = wrap.getBoundingClientRect(), [lon, lat] = stage.lonlat(e.clientX - r.left, e.clientY - r.top);
    if (!stage.cell(lon, lat)) return;
    S.custom.lat = Math.round(lat * 2) / 2; S.custom.lon = Math.round(lon * 2) / 2; drawMarks();
    toast(`Change placed at ${S.custom.lat}°N ${S.custom.lon}°E. Press Run scenario.`);
  });
  const sw = $("#swipe"); let drag = false;
  sw.addEventListener("pointerdown", e => { drag = true; sw.setPointerCapture(e.pointerId); });
  sw.addEventListener("pointermove", e => { if (!drag) return; const r = wrap.getBoundingClientRect(), b = stage.box;
    stage.swipe = clamp((e.clientX - r.left - b.x) / b.w, 0, 1); placeSwipe(); stage.draw(); });
  sw.addEventListener("pointerup", () => drag = false);
  new ResizeObserver(placeSwipe).observe(wrap);
}
function placeSwipe() { if (!stage?.box) return; $("#swipe").style.left = stage.box.x + stage.box.w * stage.swipe + "px"; }

// ---- timeline -------------------------------------------------------------------------------------------------
function buildBars() {
  if (!S.data) return;
  const D = S.data, n = nDays(), rain = [], rainW = [];
  for (let d = 0; d < n; d++) { rain.push(indiaMean(d < 3 ? slice(D.init, d, 1) : slice(D.normal, d - 3, 1)));
    rainW.push(D.whatif && d >= 3 ? indiaMean(slice(D.whatif, d - 3, 1)) : null); }
  const top = Math.max(6, ...rain, ...rainW.filter(v => v != null));
  const every = n > 18 ? 3 : 1;
  $("#bars").innerHTML = rain.map((r, d) => `<div class="day ${d < 3 ? "obs" : ""}" title="${D.dates[d]}: ${fmt(r)} mm/day${rainW[d] != null ? ` (scenario ${fmt(rainW[d])})` : ""}">
    <i class="n" style="height:${Math.max(3, r / top * 100)}%"></i>${rainW[d] != null ? `<i class="w" style="height:${Math.max(3, rainW[d] / top * 100)}%"></i>` : ""}
    <em>${d % every === 0 || d === 2 ? D.dates[d] : ""}</em></div>`).join("");
  S.series = { rain, rainW };
}
function wireTimeline() {
  const track = $("#track"); let drag = false;
  const at = e => { const r = track.getBoundingClientRect(); return clamp((e.clientX - r.left) / r.width * nDays() - .5, 0, nDays() - 1); };
  track.addEventListener("pointerdown", e => { drag = true; track.setPointerCapture(e.pointerId); stop(); S.t = at(e); renderMap(); });
  track.addEventListener("pointermove", e => { if (drag) { S.t = at(e); renderMap(); } });
  track.addEventListener("pointerup", () => { drag = false; animateTo(Math.round(S.t)); });
  $("#play").onclick = () => S.playing ? stop() : play();
  document.addEventListener("keydown", e => {
    if (!$("#tour").hidden || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
    if (e.key === " ") { e.preventDefault(); S.playing ? stop() : play(); }
    if (e.key === "ArrowRight") { stop(); animateTo(Math.min(nDays() - 1, Math.round(S.t) + 1)); }
    if (e.key === "ArrowLeft") { stop(); animateTo(Math.max(0, Math.round(S.t) - 1)); }
  });
}
let raf = null;
function play() {
  if (S.t >= nDays() - 1.01) S.t = 0;
  S.playing = true; $("#play").classList.add("on"); $("#play").setAttribute("aria-label", "Pause");
  let last = performance.now();
  const tick = now => { if (!S.playing) return; S.t = Math.min(nDays() - 1, S.t + (now - last) / 1000 * 1.25); last = now; renderMap();
    if (S.t >= nDays() - 1) stop(); else raf = requestAnimationFrame(tick); };
  raf = requestAnimationFrame(tick);
}
function stop() { S.playing = false; cancelAnimationFrame(raf); $("#play").classList.remove("on"); $("#play").setAttribute("aria-label", "Play"); }
function animateTo(target) {
  const from = S.t, t0 = performance.now();
  const step = now => { const k = Math.min(1, (now - t0) / 420), e = 1 - Math.pow(1 - k, 3); S.t = from + (target - from) * e; renderMap(); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

// ---- readout ---------------------------------------------------------------------------------------------------
function spark(n, w, curK) {
  const all = [...n, ...(w || [])].filter(v => v != null && isFinite(v)); if (!all.length) return "";
  const lo = Math.min(...all), hi = Math.max(...all), sp = hi - lo || 1, X = k => 2 + k / Math.max(1, n.length - 1) * 96, Y = v => 24 - (v - lo) / sp * 20;
  const p = a => a.map((v, k) => `${k ? "L" : "M"}${X(k).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  return `<svg class="spark" viewBox="0 0 100 26" preserveAspectRatio="none"><path d="${p(n)}" fill="none" stroke="var(--teal)" stroke-width="1.6" vector-effect="non-scaling-stroke"/>
    ${w ? `<path d="${p(w)}" fill="none" stroke="var(--amber)" stroke-width="1.6" vector-effect="non-scaling-stroke"/>` : ""}</svg>`;
}
function kpi({ label, info, n, w, unit = "", d = 0, higherIsBad = true, sparkN, sparkW, deltaUnit, chip = true }) {
  const has = w != null && isFinite(w), dv = has ? w - n : 0;
  const cls = !has || Math.abs(dv) < Math.pow(10, -d) / 2 ? "" : (dv > 0) === higherIsBad ? "bad" : "good";
  const shown = has ? w : n;
  return `<div class="kpi" ${info ? `title="${esc(info)}" data-info` : ""}><div class="kl">${label}</div>
    <div class="kv" data-to="${shown}" data-d="${d}">${fmt(n, d)}<small>${unit}</small></div>
    ${has ? `<span class="kd ${cls}">${sgn(dv, d)}${deltaUnit ?? unit} vs baseline</span>` : chip ? `<span class="kd">baseline</span>` : ""}
    ${sparkN ? spark(sparkN, sparkW) : ""}</div>`;
}
function head(title, key = true) {
  const k = key ? `<span class="key"><span><i style="background:var(--teal)"></i>Baseline</span>${S.data?.whatif ? '<span><i style="background:var(--amber)"></i>Scenario</span>' : ""}</span>` : "";
  return `<div class="ro-head"><h2>${title}</h2>${k}</div>`;
}
function renderReadout() {
  const el = $("#readout"); if (!S.data) { el.innerHTML = ""; return; }
  const D = S.data, n = D.worlds.normal, w = D.worlds.whatif;
  let h = "";
  if (S.mode === "simulate") {
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
    h += head(`Next ${D.steps} days`);
    h += `<div class="kpis">` +
      kpi({ label: "Rain over India's land, daily average", n: n.kpi.rain_mm, w: w?.kpi.rain_mm, unit: " mm", d: 1, higherIsBad: false, sparkN: n.daily.rain, sparkW: w?.daily.rain }) +
      kpi({ label: "Farmland short of rain (IMD deficient)", info: "Share of farmland whose rain over the period is at least 20% below normal.", n: n.kpi.deficit_share, w: w?.kpi.deficit_share, unit: "%", deltaUnit: " pts" }) +
      kpi({ label: "Land under heat stress, daily average", info: "Land 4.5 °C above normal or above 35 °C (daily mean).", n: mean(n.daily.heat), w: w ? mean(w.daily.heat) : null, unit: "%", d: 1, deltaUnit: " pts", sparkN: n.daily.heat, sparkW: w?.daily.heat }) +
      kpi({ label: "Monsoon wind over the Arabian Sea", info: "Average east–west wind, an index of the monsoon current.", n: n.kpi.monsoon_wind, w: w?.kpi.monsoon_wind, unit: " m/s", d: 1, higherIsBad: false }) +
      `</div>`;
    if (w) {
      h += `<div class="card"><h3>Scenario impact: ${esc(D.shock_name)}</h3><ul class="insights">${D.insights.slice(0, 6).map((s, i) => `<li style="animation-delay:${i * 70}ms">${esc(s)}</li>`).join("")}</ul></div>`;
      const rp = D.ripple;
      h += `<div class="card"><h3>How far the change spreads</h3><p>Day 1: ${rp.reach_km[0] < 50 ? "only where it was applied" : `up to ${fmt(rp.reach_km[0], 0)} km beyond`}. Day ${D.steps}: up to ${fmt(rp.reach_km.at(-1), 0)} km beyond. Local first, then spreading.</p>${lineChart([rp.reach_km], null, { unit: "km", start: 1 })}</div>`;
    } else h += `<div class="card"><h3>Run a scenario</h3><p>Pick a change on the left, for example <b style="color:var(--text)">Weaker monsoon winds</b>, and press <b style="color:var(--amber)">Run scenario</b>. The map, timeline and these numbers then compare the two futures.</p></div>`;
    h += `<div class="card"><h3>Rain over India's land, mm/day</h3>${lineChart([S.series.rain], D.whatif ? [S.series.rainW.map((v, k) => v ?? S.series.rain[k])] : null, { obs: 3, cursor: true })}</div>`;
  }
  if (S.mode === "impact") {
    h += head(`Farms, heat, floods, power`);
    h += `<div class="kpis">` +
      kpi({ label: "Farmland under water stress", info: "Share of farmland where plants get less than half the water they need.", n: n.kpi.farm_stress, w: w?.kpi.farm_stress, unit: "%", deltaUnit: " pts" }) +
      kpi({ label: `Soil moisture on farmland, day ${D.steps}`, n: n.kpi.soil, w: w?.kpi.soil, unit: "% full", higherIsBad: false, deltaUnit: " pts", sparkN: n.daily.soil, sparkW: w?.daily.soil }) +
      (n.sowing_window ? kpi({ label: "Farmland too dry to sow (Kharif window)", n: n.kpi.too_dry, w: w?.kpi.too_dry, unit: "%", deltaUnit: " pts" })
                       : kpi({ label: "Soil moisture vs normal for the date", n: n.kpi.soil_anomaly, w: w?.kpi.soil_anomaly, unit: " pts", higherIsBad: false })) +
      kpi({ label: "Flood-risk squares (IMD heavy rain)", info: ">150 mm in 3 days or >64.5 mm in a day, on land.", n: n.kpi.flood_squares, w: w?.kpi.flood_squares }) +
      Object.entries(n.wind).map(([k, v]) => kpi({ label: `${k.replace(" wind belt", "")} wind farms, output`, info: "Typical turbine output as a share of its rated power.", n: v * 100, w: w ? w.wind[k] * 100 : null, unit: "%", higherIsBad: false, deltaUnit: " pts" })).join("") +
      `</div>`;
    const wm = Object.fromEntries((w?.states || []).map(r => [r.state, r]));
    const rows = [...n.states].sort((a, b) => w ? Math.abs((wm[b.state]?.stressed_share ?? 0) - b.stressed_share) - Math.abs((wm[a.state]?.stressed_share ?? 0) - a.stressed_share) || b.squares - a.squares : b.squares - a.squares).slice(0, 12);
    h += `<div class="card"><h3>Crop water stress by state</h3><p style="margin-bottom:10px">Share of farmland under stress${w ? ", baseline vs scenario, biggest changes first" : ""}. Click a state to find it on the map.</p><div class="states">` +
      rows.map(r => { const q = wm[r.state]; return `<div class="srow ${S.selState === r.state ? "hl" : ""}" data-state="${esc(r.state)}"><span class="sn">${esc(r.state)}</span>
        <span class="sb"><i class="n" style="width:${r.stressed_share}%"></i>${q ? `<i class="w" style="width:${q.stressed_share}%"></i>` : ""}</span>
        <span class="sv"><b>${fmt(q ? q.stressed_share : r.stressed_share, 0)}%</b>${q ? ` <small>${sgn(q.stressed_share - r.stressed_share, 0)}</small>` : ""}</span></div>`; }).join("") + `</div></div>`;
    h += `<div class="card"><h3>Rain vs normal, by region</h3><div class="states">` + Object.entries(n.regions).map(([k, r]) => {
      const q = w?.regions[k], cat = p => IMD.names[[60, 20, -19.999, -59.999].findIndex(t => p >= t) === -1 ? 4 : [60, 20, -19.999, -59.999].findIndex(t => p >= t)];
      return `<div class="srow" style="cursor:default"><span class="sn">${k}</span><span class="sv" style="text-align:left">${cat(r.departure_pct)}${q ? ` → <b style="color:var(--amber)">${cat(q.departure_pct)}</b>` : ""}</span><span class="sv">${sgn(q ? q.departure_pct : r.departure_pct, 0)}%</span></div>`; }).join("") + `</div></div>`;
  }
  if (S.mode === "confidence") {
    const e = S.ens;
    h += head("How sure is it?", false);
    if (!e) h += `<div class="card"><h3>Run an ensemble</h3><p>We run 5–50 simulations, each from slightly nudged starting weather. Where they agree the forecast is confident; where they disagree it is uncertain.</p></div>`;
    else {
      const k = clamp(Math.round(S.t) - 3, 0, D.steps - 1);
      h += `<div class="kpis">` +
        kpi({ label: `Land with ≥40% chance of heavy rain, day ${k + 1}`, n: e.daily.rain_area[k], unit: "%", sparkN: e.daily.rain_area, chip: false }) +
        kpi({ label: `Land with ≥50% chance of heat stress, day ${k + 1}`, n: e.daily.heat_area[k], unit: "%", sparkN: e.daily.heat_area, chip: false }) +
        kpi({ label: "Temperature spread between runs", n: e.daily.spread[k], unit: " °C", d: 2, sparkN: e.daily.spread, chip: false }) +
        kpi({ label: "Simulations run", n: e.members, unit: "", chip: false }) + `</div>`;
      h += `<div class="card"><h3>India's land rain: 10–90% range of the runs</h3>${lineChart([S.series.rain.slice(3)], null, { band: [e.daily.rain_lo, e.daily.rain_hi], start: 1, cursor: true, off: 3 })}</div>`;
    }
    if (S.meta.calibration) h += `<div class="card"><h3>Are the chances honest?</h3><p style="margin-bottom:8px">Raw ensembles are overconfident. We correct the heavy-rain chance with how often rain really happened in 2021, a year the model never trained on: fitted on every other starting day and checked on the rest (Brier skill −0.19 → <b style="color:var(--teal)">+0.24</b>). Both halves are from one year, so this check is on the optimistic side.</p>${reliability(S.meta.calibration)}</div>`;
  }
  if (S.mode === "validation") {
    const p = S.phys, ex = S.meta.exam_overall;
    h += head("Does it behave like real weather?", false);
    if (p?.results) {
      const ok = p.results.filter(r => r.passed).length, tot = p.results.length, C = 2 * Math.PI * 34;
      h += `<div class="score"><svg viewBox="0 0 84 84"><circle class="trk" cx="42" cy="42" r="34"/><circle class="val" cx="42" cy="42" r="34" stroke-dasharray="${C}" stroke-dashoffset="${C}" data-off="${C * (1 - ok / tot)}"/><text x="42" y="49">${ok}/${tot}</text></svg>
        <p><b>Passed on this starting day</b>Off-season tests check physics that mainly applies in another season.</p></div>`;
    }
    if (ex) h += `<div class="card"><h3>Over many days, 2020–21</h3><div class="compare-bars">
      <div><span>MonsoonVerse AI</span><i style="--w:${ex.twin}%;--c:var(--teal)"></i><b>${ex.twin}%</b></div>
      <div><span>Simple fallback</span><i style="--w:${ex.fallback}%;--c:var(--faint)"></i><b>${ex.fallback}%</b></div></div></div>`;
    const res = p?.results || S.meta.tests.map(t => ({ ...t, pending: !!p?.pending }));
    h += `<ul class="tests">${res.map((r, i) => { const st = r.pending ? "wait" : r.passed === undefined ? "off" : r.passed ? "pass" : r.in_season ? "fail" : "off";
      const sym = { pass: "✓", fail: "✕", off: r.passed === undefined ? "" : "–", wait: "" }[st];
      return `<li class="test ${S.selTest === r.id ? "sel" : ""}" data-test="${r.id}" style="animation-delay:${i * 45}ms"><span class="ic ${st}">${sym}</span><div><b>${esc(r.name)}</b>
        <small>${r.value != null && r.passed !== undefined ? `Measured ${sgn(r.value, Math.abs(r.value) < 1 ? 2 : 1)} ${esc(r.unit)}${!r.in_season ? " · off-season" : ""}` : r.pending ? "Running…" : "Not run yet"}</small>
        <div class="why">${esc(r.why)}</div></div></li>`; }).join("")}</ul>`;
  }
  if (S.mode === "trace") h += traceReadout();
  el.innerHTML = h;
  el.querySelectorAll(".kv").forEach(k => animateNumber(k, +k.dataset.to, +k.dataset.d));
  el.querySelectorAll(".score .val").forEach(c => requestAnimationFrame(() => requestAnimationFrame(() => c.style.strokeDashoffset = c.dataset.off)));
  el.querySelectorAll(".srow[data-state]").forEach(r => r.onclick = () => { S.selState = S.selState === r.dataset.state ? null : r.dataset.state;
    stage.highlightState(S.selState); el.querySelectorAll(".srow").forEach(x => x.classList.toggle("hl", x.dataset.state === S.selState)); });
  el.querySelectorAll(".test").forEach(r => r.onclick = () => { S.selTest = r.dataset.test; drawMarks(); el.querySelectorAll(".test").forEach(x => x.classList.toggle("sel", x === r)); });
  stage.highlightState(S.mode === "impact" ? S.selState : null);
}
function traceReadout() {
  const T = S.trace;
  let h = head("Where does it come from?", false);
  if (!T) return h + `<div class="card"><h3>Click a place on the map</h3><p>For example Mumbai or Chennai. MonsoonVerse runs the
    simulation backwards, exactly, through the AI model, and lights up the parts of <b style="color:var(--text)">today's weather</b>
    that decide ${TV[S.tsel.var].name.toLowerCase()} there on the day you choose on the timeline.</p></div>
    <div class="card"><h3>Why it can be trusted</h3><p>The model moves information at most 4 squares (about 440 km) a day, so the
    source of any forecast must lie inside a zone that grows by that much each day. Trace draws that zone and shows how much of
    the influence falls inside it.</p></div>`;
  const k = traceDay(), D = T.days[k], v = TV[T.var], u = v.unit;
  if (!D) return h + `<div class="card"><p>Nothing upstream changes this target on day ${k + 1}.</p></div>`;
  const base = targetSeries(S.data.normal), scen = S.data.whatif ? targetSeries(S.data.whatif) : null;
  h += `<div class="card"><h3>${esc(v.name)} near ${esc(T.place)}, day ${k + 1} (${S.data.dates[k + 3]})</h3>
    <div class="kv" data-to="${base[k]}" data-d="${v.d}" style="font-size:1.6rem">${fmt(base[k], v.d)}<small> ${u}</small></div>
    <p>Baseline forecast. Drag the timeline to trace another day.</p>${spark(base, scen)}</div>`;
  const dir = D.centre_km < 60 || !D.centre_dir ? "right there" : `${fmt(D.centre_km, 0)} km ${D.centre_dir}`;
  h += `<div class="kpis">` +
    kpi({ label: "Influence reaches back up to", info: "The farthest square in today's weather that affects this target at all.", n: D.farthest_km, unit: " km", chip: false }) +
    kpi({ label: "Centre of the influence", info: "Influence-weighted centre, measured from the target.", n: D.centre_km < 60 ? 0 : D.centre_km, unit: " km", chip: false }) +
    kpi({ label: "From the target area itself", info: "Share of the influence that comes from the squares you picked.", n: D.local_pct, unit: "%", chip: false }) +
    kpi({ label: "Inside the reachable zone", info: "Share of the influence inside the dashed box. The model's design guarantees 100%.", n: D.inside_pct, unit: "%", d: 0, chip: false }) +
    `</div><p class="hint" style="margin:-10px 0 14px">Centre of influence: <b style="color:var(--text)">${dir}</b>${D.centre_dir && D.centre_km >= 60 ? " of the target" : ""}.</p>`;
  const order = D.shares.map((s, ch) => [ch, s]).sort((a, b) => b[1] - a[1]);
  h += `<div class="card"><h3>Which parts of today's weather matter</h3><div class="vbars">${order.map(([ch, s]) =>
    `<div class="vbar"><span>${TV[ch].name}</span><span class="tr-b"><i style="--w:${s}%"></i></span><b>${fmt(s, 0)}%</b></div>`).join("")}</div></div>`;
  h += `<div class="card"><h3>Where it comes from</h3><div class="vbars">${D.sources.map(sr =>
    `<div class="vbar"><span>${esc(sr.name)}</span><span class="tr-b"><i style="--w:${sr.share}%"></i></span><b>${fmt(sr.share, 0)}%</b></div>`).join("")}</div>
    ${D.edge_pct >= 10 ? `<p style="margin-top:10px">${fmt(D.edge_pct, 0)}% comes from the outer edge of the map. The model has no weather beyond it, so the edge squares stand in for air arriving from outside, and they collect that influence.</p>` : ""}</div>`;
  const est = v.delta(D.predicted), C = S.traceCheck;
  h += `<div class="card"><h3>Push it</h3>`;
  if (C && C.day === k) {
    const off = Math.abs(C.simulated - C.predicted) > 0.25 * Math.abs(C.predicted);
    h += `<p>${esc(C.name)}.</p><div class="check"><div><small>Straight-line estimate</small><b>${sgnSig(C.predicted)} ${u}</b></div>
      <div class="sim"><small>Full simulation</small><b>${sgnSig(C.simulated)} ${u}</b></div></div>
      <p style="margin-top:8px">${off ? (T.var === 1 ? "Rain responds unevenly (it cannot fall below zero and builds on itself), so the full simulation differs from the straight-line estimate. Trust the simulation." : "The full simulation differs from the straight-line estimate because the response is not a straight line at this size. Trust the simulation; try a smaller change to see them agree.")
      : "The full simulation agrees with the estimate: the trace is a faithful guide to what the model does."} The scenario is now loaded in <b style="color:var(--text)">Simulate</b> and <b style="color:var(--text)">Impact</b>.</p>`;
  } else h += `<p>A change of ${S.tsel.size}× a typical day, shaped like this map, should change the target by about <b style="color:var(--text)">±${sig(Math.abs(est))} ${u}</b>.
    Press <b style="color:var(--trace)">${T.var === 4 ? "Higher" : "More"}</b> or <b style="color:var(--trace)">${T.var === 4 ? "Lower" : "Less"}</b> to check it with the full simulation.</p>`;
  h += `</div>`;
  if (T.cells_per_day) h += `<div class="card"><h3>The dashed box</h3><p>The model passes information at most ${T.cells_per_day} squares (about ${T.cells_per_day * 110} km) a day,
    so by day ${k + 1} nothing outside the box can matter. Measured: <b style="color:var(--trace)">${fmt(D.inside_pct, D.inside_pct > 99.95 ? 0 : 1)}%</b> of the influence is inside it.</p></div>`;
  return h;
}
function lineChart(ns, ws, o = {}) {
  const Wd = 300, Hd = 120, padL = 30, padB = 18, all = [...ns.flat(), ...(ws || []).flat(), ...(o.band ? o.band.flat() : [])].filter(v => v != null && isFinite(v));
  const lo = 0, hi = Math.max(...all, 1) * 1.08, n = ns[0].length;
  const X = k => padL + k / Math.max(1, n - 1) * (Wd - padL - 6), Y = v => Hd - padB - (v - lo) / (hi - lo) * (Hd - padB - 8);
  const path = a => a.map((v, k) => `${k ? "L" : "M"}${X(k).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  let s = `<svg class="chart" viewBox="0 0 ${Wd} ${Hd}">`;
  for (const g of [0, .5, 1]) { const v = lo + (hi - lo) * g / 1.08; s += `<line class="ax" x1="${padL}" x2="${Wd - 4}" y1="${Y(v)}" y2="${Y(v)}" stroke-opacity=".5"/><text x="${padL - 4}" y="${Y(v) + 3}" text-anchor="end">${fmt(v, v < 10 ? 1 : 0)}</text>`; }
  if (o.obs) s += `<rect x="${padL}" y="4" width="${X(o.obs - 1) - padL}" height="${Hd - padB - 4}" fill="rgba(143,163,184,.08)"/><text x="${padL + 3}" y="14">observed</text>`;
  if (o.band) s += `<path class="band" d="${path(o.band[1])}L${o.band[0].map((v, k) => `${X(o.band[0].length - 1 - k).toFixed(1)},${Y(o.band[0][o.band[0].length - 1 - k]).toFixed(1)}`).join("L")}Z"/>`;
  for (const a of ns) s += `<path class="ln-n draw" d="${path(a)}"/>`;
  for (const a of ws || []) s += `<path class="ln-w draw" d="${path(a)}"/>`;
  const st = o.start ?? 0, step = n > 16 ? 5 : n > 8 ? 2 : 1;
  for (let k = 0; k < n; k += step) s += `<text x="${X(k)}" y="${Hd - 4}" text-anchor="middle">${o.obs ? (k < 3 ? (k === 2 ? "0" : k - 2) : k - 2) : k + st}</text>`;
  if (o.cursor) s += `<line class="cur" id="chart-cur" data-off="${o.off || 0}" data-n="${n}" x1="0" x2="0" y1="4" y2="${Hd - padB}"/>`;
  return s + "</svg>";
}
function renderCursor() {
  document.querySelectorAll("#chart-cur").forEach(c => { const n = +c.dataset.n, k = clamp(S.t - +c.dataset.off, 0, n - 1);
    const x = 30 + k / Math.max(1, n - 1) * (300 - 36); c.setAttribute("x1", x); c.setAttribute("x2", x); });
}
function reliability(cal) {
  const Wd = 300, Hd = 150, p = 28, X = v => p + v * (Wd - p - 8), Y = v => Hd - 18 - v * (Hd - 30);
  const mids = cal.edges.slice(0, -1).map((e, i) => (e + Math.min(1, cal.edges[i + 1])) / 2);
  let s = `<svg class="chart" viewBox="0 0 ${Wd} ${Hd}" style="height:150px"><line class="ax" x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke-dasharray="3 3"/>
    <text x="${X(.62)}" y="${Y(.72)}">perfectly honest</text>`;
  s += `<path class="ln-w draw" d="${mids.map((m, i) => `${i ? "L" : "M"}${X(m)},${Y(m)}`).join("")}"/>`;
  s += `<path class="ln-n draw" d="${mids.map((m, i) => `${i ? "L" : "M"}${X(m)},${Y(cal.observed[i])}`).join("")}"/>`;
  s += mids.map((m, i) => `<circle cx="${X(m)}" cy="${Y(cal.observed[i])}" r="2.5" fill="var(--teal)"/>`).join("");
  s += `<text x="${X(0)}" y="${Hd - 4}">0%</text><text x="${X(1)}" y="${Hd - 4}" text-anchor="end">100% of runs agree on rain</text>
    <text x="${X(0) - 4}" y="${Y(1) + 4}" text-anchor="end">100%</text><text x="${X(0) - 4}" y="${Y(0)}" text-anchor="end">0</text>
    <text x="${X(.03)}" y="${Y(.93)}" fill="var(--teal)" style="fill:var(--teal)">how often it really rained</text></svg>`;
  return s + `<div class="ro-head" style="margin:4px 0 0"><span class="key"><span><i style="background:var(--amber)"></i>Raw share of runs</span><span><i style="background:var(--teal)"></i>What really happened</span></span></div>`;
}

// ---- tour ----------------------------------------------------------------------------------------------------------
const toMode = m => () => { if (S.mode !== m) setMode(m); return new Promise(r => setTimeout(r, 250)); };
tour = new Tour([
  { title: "Welcome to MonsoonVerse", body: `<p>An AI simulator of <b>India's daily weather</b>. It reads the last three days and simulates the days ahead, one day at a time, in about a third of a second.</p><p>Then you can <b>change the weather</b> and watch a different future unfold. This tour walks you through the controls.</p>`, before: toMode("simulate") },
  { target: "[data-tour=map]", title: "The map is the simulation", side: "right", body: `<p>Each square is a ~110 km patch of India. The moving lines are the <b>simulated winds</b>.</p><p><b>Hover</b> anywhere to read the exact value, state and coordinates.</p>`, before: toMode("simulate") },
  { target: "[data-tour=layers]", title: "Choose what to see", side: "bottom", body: `<p>Switch between <b>rain, temperature, wind, pressure and moisture</b>. The colour key at the bottom explains the colours.</p>` },
  { target: "[data-tour=timeline]", title: "Move through time", side: "top", body: `<p>Press <b>play</b> or drag along the timeline. Grey bars are the 3 <b>observed</b> days; coloured bars are <b>simulated</b> days. Bar height is India's average rain.</p><p>Tip: <b>space</b> plays, <b>← →</b> step a day.</p>` },
  { target: "[data-tour=start]", title: "Pick a starting day", side: "right", body: `<p>Real weather from 2020 and 2021: a monsoon onset, a heatwave, a cyclone-season low and more. Everything re-simulates instantly.</p>` },
  { target: "[data-tour=whatif]", title: "Build a scenario", side: "right", body: `<p>Choose a change, such as <b>Weaker monsoon winds</b> or a <b>Warmer Bay of Bengal</b> (the two benchmark scenarios), set its strength, or <b>design your own</b>: click the map and tick one or more variables to change together.</p><p>The dashed outline on the map shows where the change is applied.</p>` },
  { target: "[data-tour=run]", title: "Run it", side: "right", body: `<p><b>Run scenario</b> simulates the changed world next to the baseline forecast. Amber always means the <b>scenario</b>; teal means the <b>baseline</b>.</p>` },
  { target: "[data-tour=views]", title: "Compare the two futures", side: "bottom", body: `<p><b>Difference</b> shows scenario minus baseline: red is more, blue is less. <b>Swipe</b> puts a slider on the map to wipe between the two worlds.</p>` },
  { target: "[data-tour=readout]", title: "The numbers that matter", side: "left", body: `<p>Key numbers for the period, each with its change against the baseline and a small trend line. Below: what changed, in plain words, and how far the change spread.</p>` },
  { target: "[data-tour=modes]", title: "Four more workspaces", side: "bottom", body: `<p><b>Impact</b>: soil moisture and crop stress by state, IMD rain categories, floods and wind power.</p><p><b>Trace</b>: where a forecast comes from. <b>Confidence</b>: chances from many runs. <b>Validation</b>: 11 live physics tests.</p>` },
  { target: "[data-tour=trace]", title: "Trace the source", side: "right", body: `<p>The reverse question: <b>why</b> will it rain in Mumbai on day 5? Click a place and MonsoonVerse works backwards through the model to light up the parts of today's weather that decide it.</p><p>The dashed box is the farthest a cause can be. <b>Push it</b> then tests the answer with the full simulation.</p>`, before: toMode("trace") },
  { target: "[data-tour=status]", title: "Always live", side: "bottom", body: `<p>Every map comes from a live call to the simulator; this badge shows it is connected and how long the last run took.</p>` },
  { title: "You're ready", before: toMode("simulate"), body: `<p>Try this: choose <b>Weaker monsoon winds</b>, press <b>Run scenario</b>, then press <b>play</b> and watch the change spread. Then open <b>Impact</b>.</p><p>Reopen this tour any time with <b>Take the tour</b>.</p>` },
], { onEnd: () => { try { localStorage.setItem("mv-tour", "done"); } catch {} } });

boot();
