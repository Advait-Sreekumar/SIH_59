// PS59 offline UI controller. Fetches everything from the local API (which reads
// the cached bundle) and renders on a single canvas via the shared EPSG:3031
// transform in proj3031.js. No external requests: all fetch() calls are same-origin.
"use strict";

const S = {                    // app state
  leads: [0, 1, 2, 3, 5, 7], leadIdx: 3, scenarioId: null,
  grid: null, coastline: null, scenarios: [], weights: {}, layerNames: [],
  riskCache: {}, routes: null, bergs: [], metrics: null, prov: null,
  bounds: null, view: null, waypoints: null, pickMode: null, dragPin: null,
  suppressClick: false, pinched: false, locations: [],
  zoom: 1, pan: { x: 0, y: 0 }, panning: null,
  pointers: new Map(), pinch: null,
  playing: false, playTimer: null, t0: null,
};
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : Number(x).toFixed(d);

const fetchedGetUrls = new Set();   // every same-origin GET the app issued (SW warm-up)
async function api(path, opts) {
  if (!opts || !opts.method) fetchedGetUrls.add(path);
  const r = await fetch(path, { headers: { "Accept": "application/json" }, ...opts });
  if (!r.ok) {
    const b = await r.json().catch(() => ({}));
    const detail = Array.isArray(b.detail) ? b.detail.map((d) => d.msg || JSON.stringify(d)).join("; ") : b.detail;
    const e = new Error(detail || r.statusText); e.status = r.status; throw e;
  }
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
  const wx = ox + (p.x - b.xmin) * s, wy = v.h - (oy + (p.y - b.ymin) * s);  // flip y for canvas
  return { x: (wx - v.w / 2) * S.zoom + v.w / 2 + S.pan.x,
           y: (wy - v.h / 2) * S.zoom + v.h / 2 + S.pan.y };
}
function unproject(px, py) {
  const v = S.view, b = S.bounds;
  const sx = v.w / (b.xmax - b.xmin), sy = v.h / (b.ymax - b.ymin);
  const s = Math.min(sx, sy);
  const ox = (v.w - s * (b.xmax - b.xmin)) / 2, oy = (v.h - s * (b.ymax - b.ymin)) / 2;
  const wx = (px - v.w / 2 - S.pan.x) / S.zoom + v.w / 2;
  const wy = (py - v.h / 2 - S.pan.y) / S.zoom + v.h / 2;
  return PROJ.inverse(b.xmin + (wx - ox) / s, b.ymin + (v.h - wy - oy) / s);
}

// ---- zoom / pan ---------------------------------------------------------------
// The fitted zoom-1 view is the "world"; S.zoom scales about the view centre and
// S.pan shifts it (screen px). Pan is clamped so the visible world rect never
// leaves the fitted extent — at zoom 1 the pan is exactly zero.
const ZOOM_MIN = 1, ZOOM_MAX = 8;
function clampPan() {
  const v = S.view, mx = (v.w / 2) * (S.zoom - 1), my = (v.h / 2) * (S.zoom - 1);
  S.pan.x = Math.max(-mx, Math.min(mx, S.pan.x));
  S.pan.y = Math.max(-my, Math.min(my, S.pan.y));
}
function zoomAbout(px, py, factor) {
  if (!S.view || !S.bounds) return;
  const v = S.view, z0 = S.zoom;
  const z1 = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, z0 * factor));
  if (z1 === z0) return;
  // Keep the map point under (px, py) fixed while the zoom changes.
  const wx = v.w / 2 + (px - v.w / 2 - S.pan.x) / z0;
  const wy = v.h / 2 + (py - v.h / 2 - S.pan.y) / z0;
  S.pan.x = px - v.w / 2 - (wx - v.w / 2) * z1;
  S.pan.y = py - v.h / 2 - (wy - v.h / 2) * z1;
  S.zoom = z1;
  clampPan();
  draw();
}
function resetView() { S.zoom = 1; S.pan = { x: 0, y: 0 }; draw(); }
function onMapWheel(event) {
  event.preventDefault();
  if (!S.view || !S.bounds) return;
  const rect = $("map").getBoundingClientRect();
  zoomAbout(event.clientX - rect.left, event.clientY - rect.top,
            event.deltaY < 0 ? 1.2 : 1 / 1.2);
}
function onPointerDown(event) {
  if (!S.view || !S.bounds) return;
  const rect = $("map").getBoundingClientRect();
  S.pointers.set(event.pointerId, { x: event.clientX - rect.left, y: event.clientY - rect.top });
  try { $("map").setPointerCapture(event.pointerId); } catch { }
  if (S.pointers.size === 2) {
    S.dragPin = null; S.panning = null; S.pinched = true; hideTooltip();
    const [p1, p2] = [...S.pointers.values()];
    S.pinch = { zoom0: S.zoom, pan0: { ...S.pan },
                mid0: { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 },
                dist0: Math.max(1, Math.hypot(p2.x - p1.x, p2.y - p1.y)) };
  }
}
function onPointerMove(event) {
  if (!S.pointers.has(event.pointerId) || !S.pinch || S.pointers.size < 2) return;
  const rect = $("map").getBoundingClientRect();
  S.pointers.set(event.pointerId, { x: event.clientX - rect.left, y: event.clientY - rect.top });
  const [p1, p2] = [...S.pointers.values()];
  const mid = { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 };
  const v = S.view, z0 = S.pinch.zoom0;
  const z1 = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX,
    z0 * Math.hypot(p2.x - p1.x, p2.y - p1.y) / S.pinch.dist0));
  const wx = v.w / 2 + (S.pinch.mid0.x - v.w / 2 - S.pinch.pan0.x) / z0;
  const wy = v.h / 2 + (S.pinch.mid0.y - v.h / 2 - S.pinch.pan0.y) / z0;
  S.pan.x = mid.x - v.w / 2 - (wx - v.w / 2) * z1;
  S.pan.y = mid.y - v.h / 2 - (wy - v.h / 2) * z1;
  S.zoom = z1;
  clampPan();
  draw();
}
function onPointerUp(event) {
  S.pointers.delete(event.pointerId);
  if (S.pointers.size < 2) S.pinch = null;
}

// ---- grid layer rendering ---------------------------------------------------
function drawGrid(ctx, arr, shape, gmeta, colorFn, w, h) {
  const [ny, nx] = shape, stride = gmeta.stride, step = gmeta.step;
  const lat0 = gmeta.lat_min, lon0 = gmeta.lon_min;
  for (let j = 0; j < ny; j++) {
    const latA = lat0 + (j * stride) * step, latB = latA + stride * step;
    for (let i = 0; i < nx; i++) {
      const col = colorFn(arr[j * nx + i]); if (!col) continue;
      const lonA = lon0 + (i * stride) * step, lonB = lonA + stride * step;
      const p0 = project(latA, lonA), p1 = project(latA, lonB),
            p2 = project(latB, lonB), p3 = project(latB, lonA);
      // Cull cells entirely offscreen — essential at high zoom, where the
      // visible fraction of the grid is small and pan/zoom redraw each move.
      if (Math.max(p0.x, p1.x, p2.x, p3.x) < 0 || Math.min(p0.x, p1.x, p2.x, p3.x) > w ||
          Math.max(p0.y, p1.y, p2.y, p3.y) < 0 || Math.min(p0.y, p1.y, p2.y, p3.y) > h) continue;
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
    drawGrid(ctx, decodeU8(c.shelf_u8), sh, c, (v) => v ? "rgba(120,140,180,.30)" : null, w, h);
    drawGrid(ctx, decodeU8(c.land_u8), sh, c, (v) => v ? "rgba(70,84,110,.85)" : null, w, h);
  }
  if (risk) {
    const sh = risk.shape, gm = { ...S.grid, stride: S.grid.stride };
    if ($("tog-sic").checked) drawGrid(ctx, decodeU8(risk.sic_u8), sh, gm, sicColor, w, h);
    if ($("tog-confidence").checked) drawGrid(ctx, decodeU8(risk.confidence_u8), sh, gm, confColor, w, h);
    if ($("tog-risk").checked) drawGrid(ctx, decodeU8(risk.total_u8), sh, gm, riskColor, w, h);
  }
  if ($("tog-bergs").checked) drawBergs(ctx);
  if ($("tog-routes").checked) drawRoutes(ctx);
  drawPins(ctx);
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
  const order = [["shortest", "#7f9cf5", 2], ["fastest", "#f6ad55", 2], ["recommended", "#48bb78", 3]];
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
function drawPins(ctx) {
  for (const pt of pinPoints()) {
    const p = project(pt.lat, pt.lon);
    ctx.beginPath(); ctx.arc(p.x, p.y, 5.5, 0, 2 * Math.PI);
    ctx.fillStyle = pt.key === "start" ? "#4fd1c5" : "#e8eef8"; ctx.fill();
    ctx.strokeStyle = "rgba(7,12,22,.9)"; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = "rgba(7,12,22,.9)";
    ctx.beginPath(); ctx.arc(p.x, p.y, 2, 0, 2 * Math.PI); ctx.fill();
  }
}
function drawLegend() {
  const rows = [];
  if ($("tog-risk").checked) rows.push(["linear-gradient(90deg,#f6e05e,#ff5a4d)", "navigation risk (low→high)"]);
  if ($("tog-sic").checked) rows.push(["linear-gradient(90deg,#8888ff,#ffffff)", "sea-ice concentration"]);
  if ($("tog-bergs").checked) rows.push(["#ffd479", "iceberg forecast (± 1σ)"]);
  if ($("tog-routes").checked) { rows.push(["#7f9cf5", "shortest route"]); rows.push(["#f6ad55", "fastest route"]); rows.push(["#48bb78", "recommended route"]); }
  $("legend").innerHTML = rows.map(([c, t]) =>
    `<div class="row"><span class="sw" style="background:${c}"></span>${t}</div>`).join("");
}

// ---- voyage input ------------------------------------------------------------
function setField(id, value) { $(id).value = Number(value).toFixed(2); }
function coordFromFields(prefix) {
  return { lat: Number($(`${prefix}-lat`).value), lon: Number($(`${prefix}-lon`).value) };
}
function sampleGrid(encoded, meta, lat, lon) {
  const row = Math.round((lat - meta.lat_min) / (meta.step * meta.stride));
  const col = ((Math.round((lon - meta.lon_min) / (meta.step * meta.stride)) % meta.n_lon_ds) + meta.n_lon_ds) % meta.n_lon_ds;
  if (row < 0 || row >= meta.n_lat_ds) return null;
  return decodeU8(encoded)[row * meta.n_lon_ds + col];
}
function validatePoint(point, label) {
  if (!Number.isFinite(point.lat) || !Number.isFinite(point.lon)) return `${label}: enter latitude and longitude.`;
  if (point.lat < -90 || point.lat > -60 || point.lon < -180 || point.lon > 180)
    return `${label}: outside the modeled Southern Ocean / Antarctic grid (60°S–90°S).`;
  if (S.coastline && (sampleGrid(S.coastline.land_u8, S.coastline, point.lat, point.lon) || sampleGrid(S.coastline.shelf_u8, S.coastline, point.lat, point.lon)))
    return `${label}: this grid cell is land or ice shelf and is impassable.`;
  const risk = S.riskCache[currentLead()];
  if (risk && sampleGrid(risk.total_u8, { ...S.grid, n_lat_ds: risk.shape[0], n_lon_ds: risk.shape[1] }, point.lat, point.lon) >= 216)
    return `${label}: this cell is at or above the planner's hard risk cap.`;
  return null;
}
function hasCoords() {
  const v = (id) => $(id).value.trim();
  return v("start-lat") !== "" && v("start-lon") !== "" &&
         v("goal-lat") !== "" && v("goal-lon") !== "";
}
function updatePlanButton() { $("plan-voyage").disabled = !hasCoords(); }

function setVoyageValidation(message, ok) {
  const target = $("voyage-validation"); target.textContent = message || "";
  target.className = message ? `status ${ok ? "ok" : "bad"}` : "status";
}
function selectedScenario() { return S.scenarios.find((scenario) => scenario.id === S.scenarioId); }
function setVoyageFromScenario(scenario) {
  setField("start-lat", scenario.start_latlon[0]); setField("start-lon", scenario.start_latlon[1]);
  setField("goal-lat", scenario.goal_latlon[0]); setField("goal-lon", scenario.goal_latlon[1]);
  $("vessel-select").value = scenario.vessel_class;
  setVoyageValidation("", false);
  updatePlanButton();
}
function samePoint(a, b) { return Math.abs(a.lat - b[0]) < 0.001 && Math.abs(a.lon - b[1]) < 0.001; }
function outOfGrid(point, label) {
  if (!Number.isFinite(point.lat) || !Number.isFinite(point.lon)) return `${label}: enter latitude and longitude.`;
  if (point.lat < -90 || point.lat > -60 || point.lon < -180 || point.lon > 180)
    return `${label}: outside the modeled Southern Ocean / Antarctic grid (60°S–90°S).`;
  return null;
}
async function activateVoyage() {
  const start = coordFromFields("start"), goal = coordFromFields("goal");
  const error = outOfGrid(start, "Starting position") || outOfGrid(goal, "Destination");
  if (error) { setVoyageValidation(error, false); return; }
  const vessel = $("vessel-select").value;
  // Fast path: typed points exactly match the selected preset — show its fully
  // validated cached route (with Monte-Carlo evaluation) instead of recomputing.
  const preset = selectedScenario();
  if (preset && preset.feasible !== false && vessel === preset.vessel_class &&
      samePoint(start, preset.start_latlon) && samePoint(goal, preset.goal_latlon)) {
    setVoyageValidation("Coordinates match the selected preset — showing its validated cached route.", true);
    await selectScenario(preset.id, false);
    return;
  }
  // Soft warning only: land / high-risk points are still planned — the planner
  // snaps them to the nearest navigable water and says so.
  const landWarn = validatePoint(start, "Starting position") || validatePoint(goal, "Destination");
  await planLive(start, goal, vessel, landWarn);
}
async function planLive(start, goal, vessel, landWarn) {
  const btn = $("plan-voyage"); btn.disabled = true;
  $("accept-suggestions").innerHTML = "";
  setVoyageValidation(landWarn
    ? `${landWarn} Planning anyway — the planner will snap to the nearest navigable water.`
    : "Computing live route with the A* planner…", true);
  overlay("Planning route…");
  try {
    const result = await api("/plan", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start, goal, vessel_class: vessel }) });
    applyLivePlan(result);
  } catch (e) {
    const msg = e.status ? e.message
      : "Cannot reach the local planner service — is the server running? The app itself is offline-capable; only POST /plan needs this machine's local server.";
    overlay(`Route planning failed${e.status ? ` (${e.status})` : ""}. ${msg}`, "Error");
    setVoyageValidation(msg, false);
  } finally { btn.disabled = false; }
}
function showAcceptSuggestions(error) {
  const box = $("accept-suggestions");
  const cells = error.suggested_cells || (error.suggested_cell ? [error.suggested_cell] : []);
  box.innerHTML = "";
  for (const c of cells) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `Accept suggested ${c.point} (${c.lat}, ${c.lon})`;
    b.addEventListener("click", () => {
      setField(`${c.point}-lat`, c.lat); setField(`${c.point}-lon`, c.lon);
      updatePlanButton();
      box.innerHTML = "";
      activateVoyage();
    });
    box.appendChild(b);
  }
}
function showAlternativeVessel(vesselClass) {
  const box = $("accept-suggestions");
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = `Switch to ${vesselClass} and replan`;
  b.addEventListener("click", () => {
    $("vessel-select").value = vesselClass;
    box.innerHTML = "";
    activateVoyage();
  });
  box.appendChild(b);
}
function applyLivePlan(result) {
  window.__PS59_LAST_PLAN = result;   // test hook: last /plan response (feasible or not)
  const stat = $("scenario-status");
  $("scenario-desc").textContent = "";
  if (!result.feasible) {
    S.routes = null; S.waypoints = null;
    $("download-waypoints").disabled = true;
    $("export-status").textContent = "Export unavailable: live plan infeasible.";
    const err = result.error || { code: "infeasible", message: result.failure || "No feasible route." };
    const detail = err.message + ((err.suggested_cell || err.suggested_cells)
      ? " A nearby navigable point is suggested below — accept it to replan." : "");
    $("why-text").textContent = `${detail} (${err.code})`;
    stat.textContent = "Live plan infeasible"; stat.className = "status bad";
    renderMetrics({ feasible: false, failure: detail });
    setVoyageValidation(detail, false);
    showAcceptSuggestions(err);
    if (err.alternative_vessel_class) showAlternativeVessel(err.alternative_vessel_class);
    overlay(detail, "Live plan infeasible");
    draw(); return;
  }
  // Reflect any snap-to-water in the inputs themselves, so pins match the route
  // ends and the move is visible rather than silent.
  if (result.start_snapped_to) { setField("start-lat", result.start_snapped_to[0]); setField("start-lon", result.start_snapped_to[1]); }
  if (result.goal_snapped_to) { setField("goal-lat", result.goal_snapped_to[0]); setField("goal-lon", result.goal_snapped_to[1]); }
  S.scenarioId = null; S.routes = result.routes_geo || {};
  S.waypoints = { scenario_id: null, route_variant: "recommended (live)",
                  vessel_class: result.vessel_class, waypoints: result.export_recommended };
  $("download-waypoints").disabled = false;
  $("export-status").textContent = "Live recommended route ready for the simulated export.";
  stat.textContent = "Live estimate — reduced-resolution bundle, no Monte-Carlo"; stat.className = "status ok";
  $("why-text").textContent = result.explanation || "";
  renderMetrics(result.metrics);
  const moved = [];
  if (result.start_snapped) moved.push("start");
  if (result.goal_snapped) moved.push("destination");
  setVoyageValidation(`Live route computed${moved.length ? ` (${moved.join(" and ")} moved to nearest navigable water)` : ""}.`, true);
  overlay(null); draw();
}
function useBrowserLocation() {
  if (!navigator.geolocation) { $("location-message").textContent = "Browser geolocation is unavailable. Enter an Antarctic grid position manually."; return; }
  $("location-message").textContent = "Requesting device location permission…";
  navigator.geolocation.getCurrentPosition((position) => {
    setField("start-lat", position.coords.latitude); setField("start-lon", position.coords.longitude);
    updatePlanButton();
    $("location-message").textContent = `Detected ${position.coords.latitude.toFixed(5)}°, ${position.coords.longitude.toFixed(5)}°. Confirm it or switch to a manual Antarctic grid position; this desktop demo will usually detect a location outside Antarctica.`;
    setVoyageValidation(validatePoint(coordFromFields("start"), "Detected position") || "Detected position is within the modeled grid.", !validatePoint(coordFromFields("start"), "Detected position"));
  }, () => { $("location-message").textContent = "Location permission was denied or unavailable. Enter the starting position manually."; }, { enableHighAccuracy: false, timeout: 10000 });
}
// ---- map interaction: pick start/destination, drag pins, hover tooltips -----
function setPickMode(mode) {
  S.pickMode = S.pickMode === mode ? null : mode;
  $("map").style.cursor = S.pickMode ? "crosshair" : "";
  setVoyageValidation(S.pickMode
    ? `Click the map to set the ${mode === "start" ? "starting position" : "destination"}.` : "", S.pickMode);
}
function onMapClick(event) {
  if (S.suppressClick || S.pinched) { S.suppressClick = false; S.pinched = false; return; }
  if (!S.pickMode || !S.view || !S.bounds) return;
  const mode = S.pickMode;
  const rect = $("map").getBoundingClientRect();
  const p = unproject(event.clientX - rect.left, event.clientY - rect.top);
  S.pickMode = null; $("map").style.cursor = "";
  const prefix = mode === "start" ? "start" : "goal";
  const label = mode === "start" ? "Starting position" : "Destination";
  setField(`${prefix}-lat`, p.lat); setField(`${prefix}-lon`, p.lon);
  updatePlanButton();
  const warn = validatePoint(p, label);
  setVoyageValidation(warn ? `${warn} Planning will snap to the nearest navigable water.`
                 : `${label} picked on map — compute the route.`, !warn);
  hideTooltip(); draw();
}
function pinPoints() {
  const pts = [];
  for (const key of ["start", "goal"]) {
    const c = coordFromFields(key);
    if (Number.isFinite(c.lat) && Number.isFinite(c.lon) && c.lat >= -90 && c.lat <= -60 &&
        c.lon >= -180 && c.lon <= 180) pts.push({ key, ...c });
  }
  return pts;
}
function pinAt(px, py) {
  for (const pt of pinPoints()) {
    const p = project(pt.lat, pt.lon);
    if (Math.hypot(p.x - px, p.y - py) <= 12) return pt.key;
  }
  return null;
}
function onMapMouseDown(event) {
  if (!S.view || !S.bounds || S.pickMode) return;
  const rect = $("map").getBoundingClientRect();
  const px = event.clientX - rect.left, py = event.clientY - rect.top;
  const key = pinAt(px, py);
  if (key) { S.dragPin = key; $("map").style.cursor = "grabbing"; return; }
  if (S.zoom > 1) {
    S.panning = { px, py, panX: S.pan.x, panY: S.pan.y };
    $("map").style.cursor = "grabbing";
  }
}
function onMapMouseMove(event) {
  if (!S.view || !S.bounds) return;
  const rect = $("map").getBoundingClientRect();
  const px = event.clientX - rect.left, py = event.clientY - rect.top;
  if (S.panning) {
    S.pan.x = S.panning.panX + (px - S.panning.px);
    S.pan.y = S.panning.panY + (py - S.panning.py);
    clampPan(); hideTooltip(); draw(); return;
  }
  if (S.dragPin) {
    const p = unproject(px, py);
    setField(S.dragPin === "start" ? "start-lat" : "goal-lat", p.lat);
    setField(S.dragPin === "start" ? "start-lon" : "goal-lon", p.lon);
    hideTooltip(); draw(); return;
  }
  if (S.pickMode) { $("map").style.cursor = "crosshair"; hideTooltip(); return; }
  $("map").style.cursor = pinAt(px, py) || S.zoom > 1 ? "grab" : "";
  updateRouteTooltip(px, py);
}
function onMapMouseUp() {
  if (S.panning) {
    S.panning = null; S.suppressClick = true;
    $("map").style.cursor = S.zoom > 1 ? "grab" : "";
    return;
  }
  if (!S.dragPin) return;
  const key = S.dragPin; S.dragPin = null; S.suppressClick = true;
  $("map").style.cursor = "";
  const label = key === "start" ? "Starting position" : "Destination";
  const warn = validatePoint(coordFromFields(key), label);
  setVoyageValidation(warn ? `${warn} Planning will snap to the nearest navigable water.`
                           : `${label} moved — compute the route to update.`, !warn);
  draw();
  updatePlanButton();
}
function swapPoints() {
  const s = coordFromFields("start"), g = coordFromFields("goal");
  setField("start-lat", g.lat); setField("start-lon", g.lon);
  setField("goal-lat", s.lat); setField("goal-lon", s.lon);
  setVoyageValidation("Swapped start and destination — compute the route.", true);
  updatePlanButton();
  draw();
}
function haversineKm(a, b) {   // a, b = [lon, lat]
  const rad = Math.PI / 180;
  const dLat = (b[1] - a[1]) * rad, dLon = (b[0] - a[0]) * rad;
  const h = Math.sin(dLat / 2) ** 2 +
            Math.cos(a[1] * rad) * Math.cos(b[1] * rad) * Math.sin(dLon / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.min(1, Math.sqrt(h)));
}
function updateRouteTooltip(px, py) {
  const tip = $("map-tooltip");
  if (!S.routes || !$("tog-routes").checked) { tip.classList.remove("visible"); return; }
  const order = [["shortest", "Shortest"], ["fastest", "Fastest"], ["recommended", "Recommended"]];
  let best = null;
  for (const [key, label] of order) {
    const coords = (S.routes[key] || {}).coordinates;
    if (!coords || coords.length < 2) continue;
    let cum = 0, dBest = Infinity, along = 0;
    for (let i = 0; i < coords.length - 1; i++) {
      const c0 = coords[i], c1 = coords[i + 1];
      const p0 = project(c0[1], c0[0]), p1 = project(c1[1], c1[0]);
      const segKm = haversineKm(c0, c1);
      const dx = p1.x - p0.x, dy = p1.y - p0.y, len2 = dx * dx + dy * dy;
      let t = len2 ? ((px - p0.x) * dx + (py - p0.y) * dy) / len2 : 0;
      t = Math.max(0, Math.min(1, t));
      const d = Math.hypot(px - (p0.x + t * dx), py - (p0.y + t * dy));
      if (d < dBest) { dBest = d; along = cum + t * segKm; }
      cum += segKm;
    }
    if (dBest <= 8 && (!best || dBest < best.d)) best = { label, d: dBest, along };
  }
  if (!best) { tip.classList.remove("visible"); return; }
  const p = unproject(px, py);
  tip.textContent = `${best.label} route · ${p.lat.toFixed(2)}°, ${p.lon.toFixed(2)}° · ≈${Math.round(best.along)} km along route`;
  tip.style.left = `${px + 12}px`; tip.style.top = `${py + 12}px`;
  tip.classList.add("visible");
}
function hideTooltip() { $("map-tooltip").classList.remove("visible"); }
function downloadWaypoints() {
  if (!S.waypoints) return;
  const payload = { ...S.waypoints, disclaimer: "For demonstration only. Not connected to, tested with, or validated against any real vessel systems. Not for operational use." };
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
  const link = document.createElement("a"); link.href = url; link.download = "vessel-waypoint-export-demo.json"; link.click(); URL.revokeObjectURL(url);
  $("export-status").textContent = `${payload.waypoints.length} computed recommended-route waypoints downloaded.`;
}

// ---- panels -----------------------------------------------------------------
function renderEmptyMetrics() {
  $("headline-table").innerHTML = "";
  $("secondary-table").innerHTML = "";
  $("metrics-caveat").textContent = "";
  $("why-text").textContent = "Select a scenario or enter coordinates to compute a route.";
  $("metrics-source").hidden = true;
  $("scenario-status").textContent = "";
  $("scenario-desc").textContent = "";
  $("download-waypoints").disabled = true;
  $("export-status").textContent = "";
}
function renderMetrics(m) {
  const ht = $("headline-table"), st = $("secondary-table"), src = $("metrics-source");
  if (!m || !m.feasible) {
    src.hidden = true;
    ht.innerHTML = `<tr><td>status</td><td class="cost">infeasible</td></tr>`;
    st.innerHTML = ""; $("metrics-caveat").textContent = m ? (m.failure || "") : "";
    return;
  }
  const h = m.headline, s = m.secondary;
  const hasMC = h.p_encounter_shortest !== null && h.p_encounter_shortest !== undefined;
  src.hidden = false;
  src.textContent = hasMC ? "cached preset · Monte-Carlo evaluated"
                          : "live estimate · reduced-resolution bundle · no Monte-Carlo";
  src.className = hasMC ? "tag" : "tag secondary";
  const ciTxt = h.p_reduction_ci ? ` [${fmt(h.p_reduction_ci[0], 3)}, ${fmt(h.p_reduction_ci[1], 3)}]` : "";
  const win = (h.p_reduction_ci && h.p_reduction_ci[0] > 0) ? "win" : "";
  const mcRows = hasMC ? `
    <tr><td>P(≥1 encounter)</td><td>${fmt(h.p_encounter_shortest, 3)}</td><td>${fmt(h.p_encounter_recommended, 3)}</td></tr>
    <tr><td>Δ enc-prob</td><td colspan="2" class="${win}">${fmt(h.p_reduction, 3)}${ciTxt}</td></tr>
    <tr><td>exp. encounters</td><td>${fmt(h.expected_enc_shortest, 2)}</td><td>${fmt(h.expected_enc_recommended, 2)}</td></tr>` : `
    <tr><td>encounter stats</td><td colspan="2" class="notemc">Monte-Carlo encounter probabilities are pre-computed for the four cached preset routes only — never estimated live.</td></tr>`;
  ht.innerHTML = `
    <tr><th></th><th>shortest</th><th>recomm.</th></tr>
    ${mcRows}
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

// ---- location search (GET /locations) ----------------------------------------
function locationLabel(loc) {
  let label = loc.name;
  if (loc.uncertain) label += " · coords uncertain";
  if (loc.in_grid === false || loc.lat > -60) label += " · outside modelled grid";
  else if (loc.water_access === false) label += " · no modelled water access";
  return label;
}
function applyLocation(loc) {
  const target = $("location-target").value;
  const label = target === "start" ? "Starting position" : "Destination";
  const parts = [`${loc.name} — ${loc.region} · ${loc.type}`];
  if (loc.uncertain) parts.push("coordinates are approximate");
  if (loc.in_grid === false || loc.lat > -60) {
    parts.push("outside the modelled grid (60°S–90°S) — not plannable");
    $("location-search-note").textContent = parts.join(" · ");
    setVoyageValidation(`"${loc.name}" is outside the modelled grid (60°S–90°S). Pick a location inside it or type grid coordinates.`, false);
    return;
  }
  if (loc.water_access === false) {
    parts.push("no reachable modelled water — not plannable");
    $("location-search-note").textContent = parts.join(" · ");
    setVoyageValidation(`"${loc.name}" has no reachable navigable water in the modelled coastline. Pick another location.`, false);
    return;
  }
  if (loc.on_land) parts.push("on land/ice shelf in the modelled coastline — the planner will route from the nearest open water");
  setField(`${target}-lat`, loc.lat); setField(`${target}-lon`, loc.lon);
  updatePlanButton();
  $("location-search-note").textContent = parts.join(" · ");
  const warn = outOfGrid({ lat: loc.lat, lon: loc.lon }, label) || validatePoint({ lat: loc.lat, lon: loc.lon }, label);
  if (warn) setVoyageValidation(`${warn} Move it inside the grid to plan.`, false);
  else setVoyageValidation(`${label} set from "${loc.name}" — compute the route.`, true);
  draw();
}
function wireLocationSearch() {
  const input = $("location-search");
  $("location-list").innerHTML = S.locations.map((loc) =>
    `<option value="${locationLabel(loc)}"></option>`).join("");
  input.addEventListener("change", () => {
    const name = input.value.split(" · ")[0].trim().toLowerCase();
    const loc = S.locations.find((l) => l.name.toLowerCase() === name);
    if (!loc) { $("location-search-note").textContent = ""; return; }
    applyLocation(loc);
    input.value = "";
  });
}

// ---- data loading -----------------------------------------------------------
async function loadRisk(lead) {
  if (S.riskCache[lead]) return S.riskCache[lead];
  const r = await api(`/risk/${lead}`); S.riskCache[lead] = r; return r;
}
async function selectScenario(id, populateVoyage = true) {
  S.scenarioId = id;
  const meta = S.scenarios.find((s) => s.id === id) || {};
  if (populateVoyage) setVoyageFromScenario(meta);
  $("scenario-desc").textContent = (meta.description || "").trim();
  overlay("Loading scenario…");
  try {
    const [routesResp, metrics, explain, waypointResponse] = await Promise.all([
      api(`/routes/${id}`), api(`/metrics/${id}`), api(`/explain/${id}`), api(`/routes/${id}/waypoints`)]);
    S.routes = routesResp.routes || {}; S.metrics = metrics;
    S.waypoints = waypointResponse.feasible ? waypointResponse : null;
    $("download-waypoints").disabled = !S.waypoints;
    $("export-status").textContent = S.waypoints ? "Recommended route is ready for the simulated export." : "Export unavailable: no feasible recommended route.";
    const feasible = metrics.feasible;
    const stat = $("scenario-status");
    stat.textContent = feasible ? "Cached preset — validated route (Monte-Carlo evaluated)"
                                : "Infeasible for this vessel";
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
  setLeadCaption();
  try { await loadRisk(lead); const f = await api(`/forecasts?lead=${lead}`); S.bergs = f.bergs || []; }
  catch (e) { /* keep last */ }
  draw();
}

// ---- forecast playback ------------------------------------------------------
// The served leads are the bundle's real ones ([0,1,2,3,5,7]) — one slider step
// per tick, so "about a day per second" where the model actually has a day.
function setLeadCaption() {
  const lead = currentLead();
  $("lead-caption").textContent =
    `Forecast navigation-risk field and iceberg positions, lead day ${lead} ` +
    "(model forecast, not observation).";
  const el = $("lead-date");
  if (S.t0) {
    const d = new Date(`${S.t0}T00:00:00Z`);
    d.setUTCDate(d.getUTCDate() + lead);
    el.hidden = false;
    el.textContent = `${d.toISOString().slice(0, 10)} (model t0 ${S.t0} + ${lead} d)`;
  } else { el.hidden = true; el.textContent = ""; }
}
function stopPlayback() {
  if (S.playTimer) { clearInterval(S.playTimer); S.playTimer = null; }
  if (S.playing) { S.playing = false; $("lead-play").textContent = "Play"; }
}
function tickPlayback() {
  const next = (S.leadIdx + 1) % S.leads.length;
  if (next === 0 && !$("lead-loop").checked) { stopPlayback(); return; }
  setLead(next);
}
function togglePlayback() {
  if (S.playing) { stopPlayback(); return; }
  S.playing = true;
  $("lead-play").textContent = "Pause";
  tickPlayback();
  S.playTimer = setInterval(tickPlayback, 1000);
}

// ---- init -------------------------------------------------------------------
function updateOfflineBadge() { $("badge-offline").hidden = navigator.onLine; }
window.addEventListener("online", updateOfflineBadge);
window.addEventListener("offline", updateOfflineBadge);

// Boot fetches can race first-time SW registration; once the worker controls
// this page, hand it the exact GETs used so the next offline load replays them.
function warmSwCache() {
  const ctl = navigator.serviceWorker && navigator.serviceWorker.controller;
  if (ctl && fetchedGetUrls.size) {
    ctl.postMessage({ type: "warm", urls: [...fetchedGetUrls] });
  }
}
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.addEventListener("controllerchange", warmSwCache);
}

// ---- landing gate ------------------------------------------------------------
// Full-viewport gate shown until the user acts (no auto-advance). The backdrop
// is the REAL Antarctic coastline from the bundle, rendered once to an
// offscreen canvas and rotated about the pole — an exact operation in this
// azimuthal projection (rotation about the pole = a longitude shift). Start
// fades into the app; Skip enters instantly. prefers-reduced-motion freezes
// the rotation and disables the fade.
const LANDING_SPEED = (2 * Math.PI) / 90;      // rad/s — one revolution per 90 s
const landing = {
  reduced: window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches,
  dismissed: false, globe: null, t0: performance.now(), rot: 0, raf: 0,
};

function buildLandingGlobe(c) {
  const p60 = PROJ.forward(-60, 0);
  const r60 = Math.hypot(p60.x, p60.y);       // projected radius of the -60° grid edge
  const R = 700;                              // offscreen half-size, px
  const s = R / r60;                          // px per projected metre
  const cv = document.createElement("canvas");
  cv.width = cv.height = 2 * R + 2;
  const ctx = cv.getContext("2d");
  ctx.translate(R + 1, R + 1);                // pole at centre, canvas y grows down
  const [ny, nx] = [c.n_lat_ds, c.n_lon_ds];
  const drawMask = (mask, fill) => {
    ctx.fillStyle = fill; ctx.beginPath();
    for (let j = 0; j < ny; j++) {
      const latA = c.lat_min + (j * c.stride) * c.step;
      const latB = latA + c.stride * c.step;
      for (let i = 0; i < nx; i++) {
        if (!mask[j * nx + i]) continue;
        const lonA = c.lon_min + (i * c.stride) * c.step;
        const lonB = lonA + c.stride * c.step;
        const a = PROJ.forward(latA, lonA), b = PROJ.forward(latA, lonB),
              d = PROJ.forward(latB, lonB), e = PROJ.forward(latB, lonA);
        ctx.moveTo(a.x * s, -a.y * s); ctx.lineTo(b.x * s, -b.y * s);
        ctx.lineTo(d.x * s, -d.y * s); ctx.lineTo(e.x * s, -e.y * s);
        ctx.closePath();
      }
    }
    ctx.fill();
  };
  drawMask(decodeU8(c.shelf_u8), "rgba(110,140,190,.16)");
  drawMask(decodeU8(c.land_u8), "rgba(168,194,235,.30)");
  return { cv, r60 };
}

function drawLandingFrame(now) {
  const cv = $("landing-canvas");
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.24;
  // The model grid's northern edge (the -60° ring) as a faint boundary circle.
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI);
  ctx.strokeStyle = "rgba(79,209,197,.28)"; ctx.lineWidth = 1; ctx.stroke();
  if (!landing.globe) return;
  landing.rot = landing.reduced ? 0 : ((now - landing.t0) / 1000) * LANDING_SPEED;
  ctx.save();
  ctx.translate(cx, cy); ctx.rotate(landing.rot);
  ctx.drawImage(landing.globe.cv, -R, -R, 2 * R, 2 * R);
  ctx.restore();
}

function landingFrame(now) {
  drawLandingFrame(now);
  if (!landing.dismissed && !landing.reduced)
    landing.raf = requestAnimationFrame(landingFrame);
}

function enterApp(fade) {
  if (landing.dismissed) return;
  landing.dismissed = true;
  cancelAnimationFrame(landing.raf);
  const el = $("landing");
  const remove = () => { if (el.parentNode) el.remove(); };
  if (!fade || landing.reduced) { remove(); return; }
  el.classList.add("landing-out");
  setTimeout(remove, 650);
}

function startLanding() {
  window.__PS59_LANDING_ROT = () => landing.rot;   // test hook
  $("landing-start").addEventListener("click", () => enterApp(true));
  $("landing-skip").addEventListener("click", (e) => { e.preventDefault(); enterApp(false); });
  landingFrame(performance.now());
  // Same-origin (SW-cached offline); on failure the ring-only backdrop remains.
  api("/coastline").then((c) => {
    landing.globe = buildLandingGlobe(c);
    // The animated loop picks the globe up on its next tick; reduced motion
    // stopped the loop after one frame, so redraw that single frame here.
    if (landing.reduced && !landing.dismissed)
      drawLandingFrame(performance.now());
  }).catch(() => {});
}

async function init() {
  overlay("Loading…");
  updateOfflineBadge();
  try {
    const [layers, scen, prov, coast, locs, health] = await Promise.all([
      api("/state/layers"), api("/scenarios"), api("/provenance"), api("/coastline"),
      api("/locations?limit=500"), api("/health")]);
    S.grid = layers.grid; S.leads = layers.leads_days || S.leads;
    S.layerNames = layers.layer_names || []; S.weights = layers.weights || {};
    S.scenarios = scen.scenarios; S.prov = prov; S.coastline = coast;
    S.locations = locs.locations || [];
    wireLocationSearch();

    $("footer-text").textContent = prov.footer || $("footer-text").textContent;
    const st = prov.state || {};
    $("provenance-text").textContent =
      `SIC ${st.sic || "NSIDC CDR"} · currents ${st.currents || "GLORYS12 (climatology)"} · seed ${prov.seed}`;

    const sel = $("scenario-select");
    sel.innerHTML = "<option value=\'\'>— choose a preset —</option>" +
      S.scenarios.map((s) =>
        `<option value="${s.id}">${s.id}${s.feasible === false ? " (infeasible)" : ""}</option>`).join("");
    sel.value = "";
    const vessels = [...new Set(S.scenarios.map((s) => s.vessel_class))];
    $("vessel-select").innerHTML = vessels.map((v) => `<option value="${v}">${v}</option>`).join("");
    const slider = $("lead-slider");
    slider.max = String(S.leads.length - 1);
    S.leadIdx = Math.min(3, S.leads.length - 1); slider.value = String(S.leadIdx);
    $("lead-label").textContent = `+${currentLead()} days`;
    S.t0 = (health && health.t0) || null;
    setLeadCaption();

    sel.addEventListener("change", () => {
      $("load-preset").disabled = !sel.value;
      $("preset-loaded-note").hidden = true;
    });
    slider.addEventListener("input", () => setLead(Number(slider.value)));
    $("lead-play").addEventListener("click", togglePlayback);
    $("load-preset").addEventListener("click", async () => {
      const sel = $("scenario-select");
      if (!sel.value) return;
      setVoyageFromScenario(S.scenarios.find((s) => s.id === sel.value) || {});
      updatePlanButton();
      const note = $("preset-loaded-note");
      note.textContent = "Loaded preset — coordinates replaced.";
      note.hidden = false;
      await selectScenario(sel.value, false);
    });
    ["start-lat","start-lon","goal-lat","goal-lon"].forEach((id) =>
      $(id).addEventListener("input", updatePlanButton));
    $("plan-voyage").addEventListener("click", activateVoyage);
    $("use-location").addEventListener("click", useBrowserLocation);
    $("pick-start").addEventListener("click", () => setPickMode("start"));
    $("pick-destination").addEventListener("click", () => setPickMode("goal"));
    $("swap-points").addEventListener("click", swapPoints);
    $("map").addEventListener("click", onMapClick);
    $("map").addEventListener("mousedown", onMapMouseDown);
    $("map").addEventListener("mousemove", onMapMouseMove);
    $("map").addEventListener("mouseup", onMapMouseUp);
    $("map").addEventListener("mouseleave", () => {
      hideTooltip();
      if (S.dragPin) { S.dragPin = null; $("map").style.cursor = ""; }
      S.panning = null;
    });
    $("map").addEventListener("wheel", onMapWheel, { passive: false });
    $("map").addEventListener("pointerdown", onPointerDown);
    $("map").addEventListener("pointermove", onPointerMove);
    $("map").addEventListener("pointerup", onPointerUp);
    $("map").addEventListener("pointercancel", onPointerUp);
    $("zoom-in").addEventListener("click",
      () => zoomAbout(S.view.w / 2, S.view.h / 2, 1.5));
    $("zoom-out").addEventListener("click",
      () => zoomAbout(S.view.w / 2, S.view.h / 2, 1 / 1.5));
    $("zoom-reset").addEventListener("click", resetView);
    $("download-waypoints").addEventListener("click", downloadWaypoints);
    ["coastline", "sic", "risk", "confidence", "bergs", "routes"].forEach((k) =>
      $(`tog-${k}`).addEventListener("change", draw));
    window.addEventListener("resize", draw);

    await loadRisk(currentLead());
    const f = await api(`/forecasts?lead=${currentLead()}`); S.bergs = f.bergs || [];
    overlay(null);
    requestAnimationFrame(draw);   // defer until layout is painted
    renderEmptyMetrics();
    window.__PS59_BOOTED = true;   // test hook: initial render complete
    window.__PS59_VIEW = () => ({ zoom: S.zoom, pan: { ...S.pan },
      w: S.view ? S.view.w : 0, h: S.view ? S.view.h : 0, bounds: S.bounds });
    window.__PS59_SET_ZOOM = (z) => {
      S.zoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, Number(z) || 1));
      clampPan(); draw();
    };
    warmSwCache();
  } catch (e) {
    overlay(e.status === 503
      ? "The demo bundle is not built. Run <code>python -m ps59.demo.build_bundle</code> then reload."
      : `Startup failed: ${e.message}`, "Cannot load demo");
  }
}
window.addEventListener("DOMContentLoaded", () => { startLanding(); init(); });
