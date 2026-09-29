// PS59 offline UI controller. Fetches everything from the local API (which reads
// the cached bundle) and renders on a single canvas via the shared EPSG:3031
// transform in proj3031.js. No external requests: all fetch() calls are same-origin.
"use strict";

const S = {                    // app state
  leads: [0, 1, 2, 3, 5, 7], leadIdx: 3, scenarioId: null,
  grid: null, coastline: null, scenarios: [], weights: {}, layerNames: [],
  riskCache: {}, routes: null, bergs: [], metrics: null, prov: null,
  bounds: null, view: null,
};
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : Number(x).toFixed(d);

async function api(path) {
  const r = await fetch(path, { headers: { "Accept": "application/json" } });
  if (!r.ok) { const b = await r.json().catch(() => ({})); const e = new Error(b.detail || r.statusText); e.status = r.status; throw e; }
  return r.json();
}
function decodeU8(b64) {
  const bin = atob(b64); const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function overlay(msg, big) {
  const o = $("overlay-state");
  if (!msg) { o.classList.add("hidden"); return; }
  o.innerHTML = big ? `<div><span class="big">${big}</span>${msg}</div>` : msg;
  o.classList.remove("hidden");
}

// ---- colour maps (value 0..254; 255 == no-data -> transparent) --------------
function riskColor(v) { if (v === 255) return null; const t = v / 254;
  if (t < 0.04) return null; return `rgba(${Math.round(255 * Math.min(1, t * 1.4))},${Math.round(200 * (1 - t))},60,${0.20 + 0.65 * t})`; }
function sicColor(v) { if (v === 255) return null; const t = v / 254;
  const c = Math.round(120 + 135 * t); return `rgba(${c},${c},255,${0.10 + 0.5 * t})`; }
function confColor(v) { if (v === 255) return null; const t = v / 254;
  const g = Math.round(90 + 150 * t); return `rgba(${g},${g},${g},0.45)`; }
const DOM_COLORS = ["rgba(0,0,0,0)", "rgba(255,90,77,.55)", "rgba(120,180,255,.5)", "rgba(180,140,255,.5)"];

// ---- projection / view fitting ---------------------------------------------
function fitView() {
  // Bounds = the grid's -60 ring (sampled) plus every vector feature we draw.
  let xmin = 1e30, xmax = -1e30, ymin = 1e30, ymax = -1e30;
  const add = (lat, lon) => { const p = PROJ.forward(lat, lon);
    if (p.x < xmin) xmin = p.x; if (p.x > xmax) xmax = p.x;
    if (p.y < ymin) ymin = p.y; if (p.y > ymax) ymax = p.y; };
  for (let lon = -180; lon < 180; lon += 10) add(-60, lon);   // grid edge ring
  add(-90, 0);
  for (const b of S.bergs) add(b.fc_lat, b.fc_lon);
  if (S.routes) for (const k of Object.keys(S.routes))
    for (const c of (S.routes[k].coordinates || [])) add(c[1], c[0]);
  const pad = 0.06 * Math.max(xmax - xmin, ymax - ymin);
  S.bounds = { xmin: xmin - pad, xmax: xmax + pad, ymin: ymin - pad, ymax: ymax + pad };
}
function project(lat, lon) {
  const p = PROJ.forward(lat, lon), v = S.view, b = S.bounds;
  const sx = v.w / (b.xmax - b.xmin), sy = v.h / (b.ymax - b.ymin);
  const s = Math.min(sx, sy);
  const ox = (v.w - s * (b.xmax - b.xmin)) / 2, oy = (v.h - s * (b.ymax - b.ymin)) / 2;
  return { x: ox + (p.x - b.xmin) * s, y: v.h - (oy + (p.y - b.ymin) * s) };  // flip y for canvas
}

// ---- grid layer rendering ---------------------------------------------------
function drawGrid(ctx, arr, shape, gmeta, colorFn) {
  const [ny, nx] = shape, stride = gmeta.stride, step = gmeta.step;
  const lat0 = gmeta.lat_min, lon0 = gmeta.lon_min;
  for (let j = 0; j < ny; j++) {
    const latA = lat0 + (j * stride) * step, latB = latA + stride * step;
    for (let i = 0; i < nx; i++) {
      const col = colorFn(arr[j * nx + i]); if (!col) continue;
      const lonA = lon0 + (i * stride) * step, lonB = lonA + stride * step;
      const p0 = project(latA, lonA), p1 = project(latA, lonB),
            p2 = project(latB, lonB), p3 = project(latB, lonA);
      ctx.beginPath(); ctx.moveTo(p0.x, p0.y); ctx.lineTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y); ctx.lineTo(p3.x, p3.y); ctx.closePath();
      ctx.fillStyle = col; ctx.fill();
    }
  }
}

// ---- full redraw ------------------------------------------------------------
function currentLead() { return S.leads[S.leadIdx]; }
function draw() {
  const cv = $("map"), wrap = cv.parentElement, dpr = window.devicePixelRatio || 1;
  const w = wrap.clientWidth, h = wrap.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  S.view = { w, h };
  if (!S.grid) return;
  fitView();

  const risk = S.riskCache[currentLead()];
  // coastline / land first (background)
  if ($("tog-coastline").checked && S.coastline) {
    const c = S.coastline, sh = [c.n_lat_ds, c.n_lon_ds];
    drawGrid(ctx, decodeU8(c.shelf_u8), sh, c, (v) => v ? "rgba(120,140,180,.30)" : null);
    drawGrid(ctx, decodeU8(c.land_u8), sh, c, (v) => v ? "rgba(70,84,110,.85)" : null);
  }
  if (risk) {
    const sh = risk.shape, gm = { ...S.grid, stride: S.grid.stride };
    if ($("tog-sic").checked) drawGrid(ctx, decodeU8(risk.sic_u8), sh, gm, sicColor);
    if ($("tog-confidence").checked) drawGrid(ctx, decodeU8(risk.confidence_u8), sh, gm, confColor);
    if ($("tog-risk").checked) drawGrid(ctx, decodeU8(risk.total_u8), sh, gm, riskColor);
  }
  if ($("tog-bergs").checked) drawBergs(ctx);
  if ($("tog-routes").checked) drawRoutes(ctx);
  drawLegend();
}
function drawBergs(ctx) {
  const lead = currentLead();
  for (const b of S.bergs) {
    if (Number(b.lead_days) !== lead) continue;
    const p = project(b.fc_lat, b.fc_lon);
    if (b.sigma_km) {                                   // 1-sigma uncertainty cone/ring
      const edge = project(b.fc_lat + b.sigma_km / 111.0, b.fc_lon);
      const r = Math.max(2, Math.hypot(edge.x - p.x, edge.y - p.y));
      ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(255,212,121,.14)"; ctx.fill();
      ctx.strokeStyle = "rgba(255,212,121,.5)"; ctx.lineWidth = 1; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(p.x, p.y, 2.5, 0, 2 * Math.PI);
    ctx.fillStyle = "#ffd479"; ctx.fill();
  }
}
function drawRoutes(ctx) {
  if (!S.routes) return;
  const order = [["shortest", "#7f9cf5", 2], ["recommended", "#48bb78", 3]];
  for (const [key, color, lw] of order) {
    const rt = S.routes[key]; if (!rt || !rt.coordinates) continue;
    ctx.beginPath();
    rt.coordinates.forEach((c, i) => { const p = project(c[1], c[0]);
      i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); });
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke();
    const ep = project(rt.coordinates[rt.coordinates.length - 1][1],
                       rt.coordinates[rt.coordinates.length - 1][0]);
    ctx.beginPath(); ctx.arc(ep.x, ep.y, 3.5, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill();
  }
}
function drawLegend() {
  const rows = [];
  if ($("tog-risk").checked) rows.push(["linear-gradient(90deg,#f6e05e,#ff5a4d)", "navigation risk (low→high)"]);
  if ($("tog-sic").checked) rows.push(["linear-gradient(90deg,#8888ff,#ffffff)", "sea-ice concentration"]);
  if ($("tog-bergs").checked) rows.push(["#ffd479", "iceberg forecast (± 1σ)"]);
  if ($("tog-routes").checked) { rows.push(["#7f9cf5", "shortest route"]); rows.push(["#48bb78", "recommended route"]); }
  $("legend").innerHTML = rows.map(([c, t]) =>
    `<div class="row"><span class="sw" style="background:${c}"></span>${t}</div>`).join("");
}

// ---- panels -----------------------------------------------------------------
function renderMetrics(m) {
  const ht = $("headline-table"), st = $("secondary-table");
  if (!m || !m.feasible) {
    ht.innerHTML = `<tr><td>status</td><td class="cost">infeasible</td></tr>`;
    st.innerHTML = ""; $("metrics-caveat").textContent = m ? (m.failure || "") : "";
    return;
  }
  const h = m.headline, s = m.secondary;
  const ciTxt = h.p_reduction_ci ? ` [${fmt(h.p_reduction_ci[0], 3)}, ${fmt(h.p_reduction_ci[1], 3)}]` : "";
  const win = (h.p_reduction_ci && h.p_reduction_ci[0] > 0) ? "win" : "";
  ht.innerHTML = `
    <tr><th></th><th>shortest</th><th>recomm.</th></tr>
    <tr><td>P(≥1 encounter)</td><td>${fmt(h.p_encounter_shortest, 3)}</td><td>${fmt(h.p_encounter_recommended, 3)}</td></tr>
    <tr><td>Δ enc-prob</td><td colspan="2" class="${win}">${fmt(h.p_reduction, 3)}${ciTxt}</td></tr>
    <tr><td>exp. encounters</td><td>${fmt(h.expected_enc_shortest, 2)}</td><td>${fmt(h.expected_enc_recommended, 2)}</td></tr>
    <tr><td>mean cell risk</td><td>${fmt(h.mean_risk_shortest, 3)}</td><td>${fmt(h.mean_risk_recommended, 3)}</td></tr>
    <tr><td>max cell risk</td><td>${fmt(h.max_risk_shortest, 3)}</td><td>${fmt(h.max_risk_recommended, 3)}</td></tr>
    <tr><td>added time (h)</td><td colspan="2" class="cost">${fmt(h.added_time_h, 1)}</td></tr>
    <tr><td>added distance</td><td colspan="2" class="cost">${fmt(h.added_distance_km, 0)} km (${fmt(h.distance_overhead_pct, 0)}%)</td></tr>`;
  st.innerHTML = `
    <tr><th></th><th>shortest</th><th>recomm.</th></tr>
    <tr><td>risk-hours</td><td>${fmt(s.risk_hours_shortest, 2)}</td><td>${fmt(s.risk_hours_recommended, 2)}</td></tr>
    <tr><td>risk-exp/100km</td><td>${fmt(s.risk_exp_per_100km_shortest, 3)}</td><td>${fmt(s.risk_exp_per_100km_recommended, 3)}</td></tr>
    <tr><td>distance (km)</td><td>${fmt(s.distance_km_shortest, 0)}</td><td>${fmt(s.distance_km_recommended, 0)}</td></tr>
    <tr><td>time (h)</td><td>${fmt(s.time_h_shortest, 0)}</td><td>${fmt(s.time_h_recommended, 0)}</td></tr>
    <tr><td>λ (rule)</td><td colspan="2">${fmt(s.recommended_lambda, 2)}</td></tr>`;
  $("metrics-caveat").textContent = m.caveat || "";
}

// ---- data loading -----------------------------------------------------------
async function loadRisk(lead) {
  if (S.riskCache[lead]) return S.riskCache[lead];
  const r = await api(`/risk/${lead}`); S.riskCache[lead] = r; return r;
}
async function selectScenario(id) {
  S.scenarioId = id;
  const meta = S.scenarios.find((s) => s.id === id) || {};
  $("scenario-desc").textContent = (meta.description || "").trim();
  overlay("Loading scenario…");
  try {
    const [routesResp, metrics, explain] = await Promise.all([
      api(`/routes/${id}`), api(`/metrics/${id}`), api(`/explain/${id}`)]);
    S.routes = routesResp.routes || {}; S.metrics = metrics;
    const feasible = metrics.feasible;
    const stat = $("scenario-status");
    stat.textContent = feasible ? "Feasible — route planned" : "Infeasible for this vessel";
    stat.className = "status " + (feasible ? "ok" : "bad");
    $("why-text").textContent = explain.explanation ||
      (feasible ? "No detour needed." : (explain.failure || "No feasible route."));
    renderMetrics(metrics);
    overlay(feasible ? null : (explain.failure || "No feasible route for this vessel on this grid."),
            feasible ? null : "Scenario infeasible");
  } catch (e) {
    overlay(`Could not load scenario (${e.status || ""}). ${e.message}`, "Error");
  }
  draw();
}
async function setLead(idx) {
  S.leadIdx = idx; const lead = currentLead();
  $("lead-label").textContent = `+${lead} day${lead === 1 ? "" : "s"}`;
  try { await loadRisk(lead); const f = await api(`/forecasts?lead=${lead}`); S.bergs = f.bergs || []; }
  catch (e) { /* keep last */ }
  draw();
}

// ---- init -------------------------------------------------------------------
async function init() {
  overlay("Loading…");
  try {
    const [layers, scen, prov, coast] = await Promise.all([
      api("/state/layers"), api("/scenarios"), api("/provenance"), api("/coastline")]);
    S.grid = layers.grid; S.leads = layers.leads_days || S.leads;
    S.layerNames = layers.layer_names || []; S.weights = layers.weights || {};
    S.scenarios = scen.scenarios; S.prov = prov; S.coastline = coast;

    $("badge-t0").textContent = `t0 ${prov.risk?.t0 || "—"}`;
    $("badge-model").textContent = `model ${prov.risk?.chosen_model || "—"}`;
    $("footer-text").textContent = prov.footer || $("footer-text").textContent;
    const st = prov.state || {};
    $("provenance-text").textContent =
      `SIC ${st.sic || "NSIDC CDR"} · currents ${st.currents || "GLORYS12 (climatology)"} · seed ${prov.seed}`;

    const sel = $("scenario-select");
    sel.innerHTML = S.scenarios.map((s) =>
      `<option value="${s.id}">${s.id}${s.feasible === false ? " (infeasible)" : ""}</option>`).join("");
    const slider = $("lead-slider");
    slider.max = String(S.leads.length - 1);
    S.leadIdx = Math.min(3, S.leads.length - 1); slider.value = String(S.leadIdx);
    $("lead-label").textContent = `+${currentLead()} days`;

    sel.addEventListener("change", () => selectScenario(sel.value));
    slider.addEventListener("input", () => setLead(Number(slider.value)));
    ["coastline", "sic", "risk", "confidence", "bergs", "routes"].forEach((k) =>
      $(`tog-${k}`).addEventListener("change", draw));
    window.addEventListener("resize", draw);

    await loadRisk(currentLead());
    const f = await api(`/forecasts?lead=${currentLead()}`); S.bergs = f.bergs || [];
    overlay(null);
    await selectScenario(S.scenarios[0].id);
  } catch (e) {
    overlay(e.status === 503
      ? "The demo bundle is not built. Run <code>python -m ps59.demo.build_bundle</code> then reload."
      : `Startup failed: ${e.message}`, "Cannot load demo");
  }
}
window.addEventListener("DOMContentLoaded", init);
