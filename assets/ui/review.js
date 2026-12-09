/* Data review page. Everything shown comes from the packed data set (src/chehili/viz/review.py). */
"use strict";
const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const num = (x, d = 0) => x == null ? "–" : Number(x).toLocaleString("en", { maximumFractionDigits: d });
const pct = (x) => x == null ? "–" : num(100 * x) + " %";
const utc = (t) => Date.parse(t.slice(0, 10) + "T" + (t.slice(11) || "00:00") + "Z");

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "class") e.className = v;
    else if (k in e) e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter((x) => x != null));
  return e;
}
function sv(tag, a = {}, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in a) e.setAttribute(k, a[k]);
  if (text != null) e.textContent = text;
  return e;
}
function select(label, options, value, on) {
  const s = el("select", { onchange: () => on(s.value) }, options.map((o) => {
    const [v, t] = Array.isArray(o) ? o : [o, o];
    return el("option", { value: v, selected: String(v) === String(value) }, String(t));
  }));
  return el("label", { class: "field" }, label, s);
}
const button = (text, on, more = {}) => el("button", { class: "btn secondary", onclick: on, ...more }, text);
const slider = (label, value, on) => el("label", { class: "field" }, label,
  el("input", { type: "range", min: 0, max: 1, step: 0.05, value, oninput: (e) => on(+e.target.value) }));
const facts = (o) => el("dl", {}, Object.entries(o).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v))]));
const key = (items) => el("div", { class: "key" }, items.map(([c, t, k]) => el("span", {}, el("i", { class: k || "", style: `background:${c}` }), t)));
const small = (t) => el("p", { class: "small soft" }, t);
const tip = $("#tip");
function say(e, text) {
  tip.textContent = text;
  tip.style.display = text ? "block" : "none";
  if (!text) return;
  tip.style.left = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = e.clientY - 36 + "px";
}

/* charts: one series each */
const W = 350, H = 130, LEFT = 40;
function nice(m) {
  const p = 10 ** Math.floor(Math.log10(m || 1));
  return [1, 2, 5, 10].map((k) => k * p).find((k) => k >= m);
}
function frame(top, label) {
  const s = sv("svg", { class: "chart", viewBox: `0 0 ${W} ${H + 20}`, role: "img", "aria-label": label });
  [0, 0.5, 1].forEach((f) => {
    const y = H - f * (H - 10);
    s.append(sv("line", { class: "grid", x1: LEFT, x2: W, y1: y, y2: y }), sv("text", { x: LEFT - 5, y: y + 4, "text-anchor": "end" }, num(top * f, 1)));
  });
  return s;
}
function bars(data, color) {
  const top = nice(Math.max(2, ...data.map((d) => d[1]))), w = (W - LEFT) / data.length;
  const s = frame(top, data.map((d) => d.join(": ")).join(", "));
  data.forEach(([k, v, short], i) => {
    const h = v / top * (H - 10), x = LEFT + i * w, b = Math.min(24, w - 2), r = Math.min(4, h, b / 2);
    if (v) s.append(sv("path", { fill: color, d: `M${x + (w - b) / 2} ${H}v${r - h}q0 ${-r} ${r} ${-r}h${b - 2 * r}q${r} 0 ${r} ${r}v${h - r}z` }));
    if (short) s.append(sv("text", { x: x + w / 2, y: H + 15, "text-anchor": "middle" }, short));
    const hit = sv("rect", { class: "hit", x, y: 0, width: w, height: H });
    hit.addEventListener("pointermove", (e) => say(e, `${num(v)} in ${k}`));
    hit.addEventListener("pointerleave", (e) => say(e, ""));
    s.append(hit);
  });
  return s;
}
function line(xs, ys, text, color, ticks, steps) {
  const top = nice(Math.max(1, ...ys)), x0 = xs[0], dx = (xs.at(-1) - x0) || 1;
  const X = (x) => LEFT + 4 + (x - x0) / dx * (W - LEFT - 10), Y = (y) => H - Math.max(0, y) / top * (H - 10);
  const s = frame(top, "Curve over time");
  ticks.forEach(([x, t, a]) => s.append(sv("text", { x: X(x), y: H + 15, "text-anchor": a || "start" }, t)));
  const d = xs.map((x, i) => !i ? `M${X(x)} ${Y(ys[0])}` : steps ? `H${X(x)}V${Y(ys[i])}` : `L${X(x)} ${Y(ys[i])}`).join("");
  s.append(sv("path", { d, fill: "none", stroke: color, "stroke-width": steps ? 2 : 1.25, "stroke-linejoin": "round" }));
  if (steps) xs.forEach((x, i) => s.append(sv("circle", { cx: X(x), cy: Y(ys[i]), r: 4, fill: color, stroke: css("--surface"), "stroke-width": 2 })));
  const hair = sv("line", { y1: 0, y2: H, stroke: css("--text-soft"), visibility: "hidden" });
  const hit = sv("rect", { class: "hit", x: LEFT, y: 0, width: W - LEFT, height: H });
  s.append(hair, hit);
  hit.addEventListener("pointermove", (e) => {
    const b = s.getBoundingClientRect(), q = (e.clientX - b.left) / b.width * W;
    let k = 0;
    xs.forEach((x, i) => { if (Math.abs(X(x) - q) < Math.abs(X(xs[k]) - q)) k = i; });
    hair.setAttribute("x1", X(xs[k])); hair.setAttribute("x2", X(xs[k])); hair.setAttribute("visibility", "visible");
    say(e, text(k));
  });
  hit.addEventListener("pointerleave", (e) => { hair.setAttribute("visibility", "hidden"); say(e, ""); });
  return s;
}

/* map */
const map = L.map("map", { preferCanvas: true, zoomSnap: 0.5 }), HOME = META.box, layer = L.layerGroup().addTo(map);
map.fitBounds(HOME);
map.createPane("pics").style.zIndex = 350;
L.control.scale({ imperial: false }).addTo(map);
const eox = (y) => L.tileLayer(`https://tiles.maps.eox.at/wmts/1.0.0/${y === 2016 ? "s2cloudless" : "s2cloudless-" + y}_3857/default/g/{z}/{y}/{x}.jpg`,
  { maxNativeZoom: 14, maxZoom: 18, attribution: `Sentinel-2 cloudless ${y} by EOX (contains modified Copernicus Sentinel data)` });
const YEARS = [2016, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];
const BASE = {
  none: null,
  esri: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 18, attribution: "Imagery: Esri, Maxar, Earthstar Geographics" }),
};
YEARS.forEach((y) => { BASE[y] = eox(y); });
let base = null, baseName = "esri", baseSelect = null;
function setBase(n) {
  baseName = String(n);
  if (base) map.removeLayer(base);
  base = BASE[n];
  if (base) base.addTo(map);
  if (baseSelect) baseSelect.value = baseName;
}
function basePick() {
  const f = select("Background", [["esri", "Detailed imagery (recent)"], ...YEARS.map((y) => [y, `Satellite, year ${y}`]), ["none", "None"]], baseName, setBase);
  baseSelect = f.querySelector("select");
  return f;
}
META.gov.forEach((g) => L.geoJSON(g, { style: { color: "#fff", weight: 1.5, fill: false, opacity: 0.8 }, interactive: false }).addTo(map));
const pick = (o, i) => Object.fromEntries(Object.keys(o).filter((k) => Array.isArray(o[k])).map((k) => [k, o[k][i]]));

/* marks made by the reader, kept in this browser */
const STORE = "chehili-review-" + META.version;
let memo = {};
try { memo = JSON.parse(localStorage.getItem(STORE) || "{}"); } catch { /* private window */ }
function mark(id, v) {
  if (memo[id] === v) delete memo[id]; else memo[id] = v;
  try { localStorage.setItem(STORE, JSON.stringify(memo)); } catch { /* kept until the page closes */ }
}

const FIRE = css("--detection"), BLUE = css("--select"), side = $("#side");
const OUTLINE = { color: "#00e5ff", weight: 2, fill: false };
const S = { year: "all", gov: "all", kind: "forest", sensor: "s2", show: "warn", scar: 0, growth: 0, tier: "A",
  layer: "forest_mask", month: "2021_07", wx: "fwi", day: 0, samples: 2021 };
const years = [...new Set(FIRES.start_utc.map((t) => t.slice(0, 4)))].sort(), govs = [...new Set(FIRES.governorate)].sort();
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const detOf = new Map();
DETECTIONS.event.forEach((e, i) => { if (detOf.has(e)) detOf.get(e).push(i); else detOf.set(e, [i]); });
/* a detection is the centre of a pixel about 375 m wide */
const dot = (k) => L.circle([DETECTIONS.latitude[k], DETECTIONS.longitude[k]], { radius: 187, color: "#fff", weight: 1, fillColor: FIRE, fillOpacity: 0.4 })
  .bindTooltip(`${DETECTIONS.time_utc[k]} UTC, ${DETECTIONS.frp_mw[k]} MW`);
const pager = (i, n, go) => el("div", { class: "row" }, button("Previous", () => go(-1)), button("Next", () => go(1)), el("span", { class: "soft" }, `${i + 1} of ${n}`));

const VIEWS = {
  Checks() {
    const look = META.checks.filter((c) => !c.ok).length, votes = Object.entries(memo), bad = votes.filter((b) => b[1] === "bad").map((b) => b[0]);
    side.append(
      el("h1", {}, `${META.checks.length - look} checks passed, ${look} to look at`),
      el("p", { class: "soft" }, "These tests read the files exactly as they will be published. “Look” is not always an error: it is something to know before publishing."),
      el("div", {}, META.checks.map((c) => el("div", { class: "result" + (c.ok ? "" : " look") }, el("b", {}, c.ok ? "✓ OK" : "● Look"),
        el("div", {}, el("div", {}, `${c.part}: ${c.text}`), c.detail ? el("div", { class: "small soft" }, c.detail) : null)))),
      facts({ "Forest fires, May to October, seen only once (cannot be confirmed)": num(META.single), "Forest fires, May to October, whose type NASA has not checked yet": num(META.unchecked) }),
      el("h2", {}, "Your marks"),
      el("p", { class: "soft" }, votes.length ? `${votes.length - bad.length} marked good, ${bad.length} marked as a problem.` : "In the Burn scars view, mark each scar as good or as a problem. The list appears here."));
    if (bad.length) side.append(el("textarea", { readOnly: true, rows: 5, "aria-label": "Scars marked as a problem", value: bad.join(", ") }));
  },

  Fires() {
    const counts = el("div", { class: "stack" }), card = el("div", { class: "stack" }), F = FIRES;
    const KIND = {
      forest: (i) => F.in_forest[i] && F.in_season[i],
      once: (i) => F.in_forest[i] && F.in_season[i] && F.n_detections[i] === 1,
      other: (i) => !F.in_forest[i] && !F.steady_heat[i],
      heat: (i) => F.steady_heat[i],
      all: () => true,
    };
    const draw = () => {
      layer.clearLayers();
      card.replaceChildren();
      const ok = F.event.map((_, i) => i).filter((i) => (S.gov === "all" || F.governorate[i] === S.gov) && KIND[S.kind](i));
      const shown = ok.filter((i) => S.year === "all" || F.start_utc[i].startsWith(S.year)), month = Array(12).fill(0), year = {};
      ok.forEach((i) => { const y = F.start_utc[i].slice(0, 4); year[y] = (year[y] || 0) + 1; });
      shown.forEach((i) => {
        month[+F.start_utc[i].slice(5, 7) - 1]++;
        L.circleMarker([F.latitude[i], F.longitude[i]], { radius: Math.min(12, 3.5 + Math.sqrt(F.n_detections[i]) / 1.5), color: "#fff", weight: 1, fillColor: FIRE, fillOpacity: 0.85 })
          .on("click", () => open(i)).addTo(layer);
      });
      counts.replaceChildren(el("div", {}, el("div", { class: "big" }, num(shown.length)), "on the map"),
        el("h2", {}, "Per year"), bars(years.map((y, i) => [y, year[y] || 0, i % 2 ? "" : y]), FIRE),
        el("h2", {}, "Per month"), bars(month.map((v, i) => [MONTHS[i], v, MONTHS[i][0]]), FIRE));
    };
    const open = (i) => {
      const f = pick(F, i);
      layer.clearLayers();
      (detOf.get(f.event) || []).forEach((k) => dot(k).addTo(layer));
      map.setView([f.latitude, f.longitude], 14);
      card.replaceChildren(el("h2", {}, `Fire ${f.event}, ${f.governorate}`),
        facts({ "First seen (UTC)": f.start_utc, "Last seen (UTC)": f.last_utc, Detections: f.n_detections, "Fire power, sum (MW)": num(f.frp_sum_mw, 1),
          "In forest": f.in_forest ? "yes" : "no", "Type checked by NASA": f.unchecked_type ? "not yet" : "yes", "Steady heat": f.steady_heat ? "yes, probably not a vegetation fire" : "no" }),
        button("Back to all fires", () => { draw(); map.fitBounds(HOME); }));
      side.scrollTop = 0;
    };
    side.append(el("h1", {}, "Fires"), card,
      select("Show", [["forest", "Forest fires, May to October"], ["once", "Forest fires seen only once"], ["other", "Outside the forest"], ["heat", "Steady heat (industry, waste)"], ["all", "Everything"]], S.kind, (v) => { S.kind = v; draw(); }),
      el("div", { class: "row" }, select("Year", [["all", "All"], ...years], S.year, (v) => { S.year = v; draw(); }), select("Governorate", [["all", "All"], ...govs], S.gov, (v) => { S.gov = v; draw(); })),
      basePick(), counts, small("Bigger circle: more detections. Click a fire to see its detections."),
      el("h2", {}, "Places with steady heat"), small("Hot on many nights: probably industry or burning waste. Click one and look at the imagery."),
      el("div", { class: "list" }, PLACES.days.map((d, i) => el("button", { onclick: () => { setBase("esri"); map.setView([PLACES.latitude[i], PLACES.longitude[i]], 15); } },
        el("span", {}, PLACES.governorate[i]), el("span", { class: "soft" }, `${d} days, ${PLACES.winter_days[i]} from November to April`)))));
    map.fitBounds(HOME);
    draw();
  },

  "Burn scars"() {
    const box = el("div", { class: "stack" });
    let list = [], opacity = 0.85, pic = null;
    const id = (i) => `${S.sensor}-${SCARS[S.sensor].effis_id[i]}`;
    const KEEP = { all: () => true, warn: (i) => SCARS[S.sensor].flags[i], todo: (i) => !memo[id(i)], bad: (i) => memo[id(i)] === "bad" };
    const refresh = () => { list = SCARS[S.sensor].effis_id.map((_, i) => i).filter(KEEP[S.show]); S.scar = 0; draw(); };
    const go = (d) => { S.scar = (S.scar + d + list.length) % list.length; draw(); };
    const draw = () => {
      layer.clearLayers();
      if (!list.length) { box.replaceChildren(el("p", {}, "No scar in this list.")); return; }
      const i = list[S.scar], f = pick(SCARS[S.sensor], i), y = +f.fire_date.slice(0, 4), g = GROWTH.effis_id.indexOf(f.effis_id);
      pic = L.imageOverlay(`sev/${S.sensor}/${f.effis_id}.png`, f.box, { opacity, pane: "pics", className: "px" }).addTo(layer);
      if (f.shape) L.geoJSON(f.shape, { style: { color: "#fff", weight: 1, fill: false }, interactive: false }).addTo(layer);
      if (g >= 0 && GROWTH.shape[g]) L.geoJSON(GROWTH.shape[g], { style: OUTLINE, interactive: false }).addTo(layer);
      map.fitBounds(f.box);
      const before = YEARS.filter((x) => x < y).at(-1), after = YEARS.find((x) => x > y);
      const vote = (v, t) => button(t, () => { mark(id(i), v); if (memo[id(i)]) go(1); else draw(); }, { "aria-pressed": String(memo[id(i)] === v) });
      box.replaceChildren(pager(S.scar, list.length, go), el("h2", {}, `${f.governorate || "Outside the ten governorates"}, ${f.fire_date}`));
      if (f.flags) box.append(el("p", { class: "note" }, `Warning: ${f.flags}`));
      box.append(el("div", { class: "row" }, vote("ok", "Looks right"), vote("bad", "Problem")),
        el("div", { class: "row" }, button(before ? `Image of ${before}` : "No image before", () => setBase(before), { disabled: !before }), button(after ? `Image of ${after}` : "No image after", () => setBase(after), { disabled: !after })),
        slider("Scar visibility", opacity, (v) => { opacity = v; pic.setOpacity(v); }),
        facts({ "EFFIS number": f.effis_id, "Area here (ha)": num(f.scar_ha), "Area in EFFIS (ha)": num(f.effis_ha), "Overlap with EFFIS": pct(f.iou_effis), "Overlap between satellites": pct(f.iou_sensors),
          "Without clear image": pct(f.unknown_share), "Clear images before / after": `${num(f.n_pre)} / ${num(f.n_post)}`, "High severity (ha)": num(f.sev4_ha) }));
    };
    side.append(el("h1", {}, "Burn scars"),
      el("div", { class: "row" }, select("Satellite", [["s2", "Sentinel-2, 20 m"], ["landsat", "Landsat, 30 m"]], S.sensor, (v) => { S.sensor = v; refresh(); }),
        select("Show", [["warn", "With a warning"], ["all", "All"], ["todo", "Not marked yet"], ["bad", "My problems"]], S.show, (v) => { S.show = v; refresh(); })),
      key([[META.severity[1], "Low"], [META.severity[2], "Moderate-low"], [META.severity[3], "Moderate-high"], [META.severity[4], "High"], [META.severity[255], "No clear image"], [OUTLINE.color, "EFFIS outline, big fires only", "line"]]),
      box, basePick(), small("A yearly image mixes the whole year, so a scar shows best in the year after the fire."));
    refresh();
  },

  "Fire growth"() {
    const SAT = { N: "Suomi-NPP", N20: "NOAA-20", N21: "NOAA-21" };
    const box = el("div", { class: "stack" });
    let list = [];
    const refresh = () => { list = GROWTH.effis_id.map((_, i) => i).filter((i) => S.tier === "all" || GROWTH.tier[i] === S.tier).sort((a, b) => GROWTH.area_ha[b] - GROWTH.area_ha[a]); S.growth = 0; draw(); };
    const go = (d) => { S.growth = (S.growth + d + list.length) % list.length; draw(); };
    const draw = () => {
      layer.clearLayers();
      const f = pick(GROWTH, list[S.growth]), st = GROWTH.steps[f.effis_id];
      const b = L.geoJSON(f.shape, { style: OUTLINE, interactive: false }).addTo(layer).getBounds().pad(0.15);
      map.fitBounds(b);
      const P = GROWTH.points[f.effis_id], n = P ? P.time_utc.length : 0;
      for (let k = 0; k < n; k++) {
        L.circle([P.latitude[k], P.longitude[k]], { radius: 187, color: "#fff", weight: 1, fillColor: FIRE, fillOpacity: 0.4 })
          .bindTooltip(`${P.time_utc[k]} UTC, ${SAT[P.satellite[k]] || P.satellite[k]}, ${P.frp_mw[k]} MW`).addTo(layer);
      }
      box.replaceChildren(pager(S.growth, list.length, go), el("h2", {}, `${f.governorate || (f.country === "DZ" ? "Algeria" : "Outside the ten governorates")}, ${f.fire_date.slice(0, 10)}`));
      if (st && st.time_utc.length > 1) {
        const T = st.time_utc.map(utc);
        box.append(small("Area seen burning so far (ha)"), line(T, st.seen_ha, (k) => `${num(st.seen_ha[k])} ha, ${st.time_utc[k]} UTC`, FIRE, [[T[0], st.time_utc[0].slice(5)], [T.at(-1), st.time_utc.at(-1).slice(5), "end"]], true));
      } else box.append(el("p", {}, "Fewer than two satellite passes: there is no growth to draw."));
      box.append(facts({ "EFFIS number": f.effis_id, "Area in EFFIS (ha)": num(f.area_ha), "Seen by VIIRS": pct(f.seen_share), "Satellite passes": f.n_overpasses, Quality: f.tier, Use: f.role, "Detections on the map": n }));
    };
    side.append(el("h1", {}, "Fire growth"), select("Quality", [["A", "A"], ["B", "B"], ["C", "C"], ["all", "All"]], S.tier, (v) => { S.tier = v; refresh(); }), box,
      key([[OUTLINE.color, "EFFIS outline", "line"], [FIRE, "VIIRS detection", "dot"]]), basePick(),
      small("The quality letters are explained in the Files view. The map shows the detections behind the curve: every VIIRS satellite, in Tunisia and Algeria."));
    refresh();
  },

  async Weather() {
    const X = META.wx, n = X.lat.length, box = el("div", { class: "stack" }), d0 = utc(X.day0), day = (t) => Math.round((utc(t) - d0) / 864e5);
    const date = (i) => new Date(d0 + i * 864e5).toISOString().slice(0, 10);
    const NAME = { fwi: "Fire Weather Index", t2m_c: "Temperature", rh_pct: "Humidity", wind_max_kmh: "Strongest wind", rain24_mm: "Rain", dc: "Drought code" };
    let cell = 0, cells = [], a, lim;
    X.lat.forEach((v, i) => { if (Math.hypot(v - 36.7, X.lon[i] - 8.7) < Math.hypot(X.lat[cell] - 36.7, X.lon[cell] - 8.7)) cell = i; });
    S.day = S.day || day("2021-08-10");
    const load = async () => {
      const k = S.wx;
      if (!window["WX_" + k]) await new Promise((ok, no) => document.head.append(el("script", { src: `d/wx_${k}.js`, onload: ok, onerror: no })));
      if (typeof window["WX_" + k] === "string") window["WX_" + k] = Uint8Array.from(atob(window["WX_" + k]), (c) => c.charCodeAt(0));
      if (k === S.wx) { a = window["WX_" + k]; lim = X.vars[k].lim; }
    };
    const val = (d, c) => lim[0] + a[d * n + c] / 255 * (lim[1] - lim[0]);
    const draw = () => {
      cells.forEach((r, i) => r.setStyle({ fillColor: META.seq[Math.floor(a[S.day * n + i] / 51.2)], color: i === cell ? "#000" : "#fff", weight: i === cell ? 3 : 0.3 }));
      const y = date(S.day).slice(0, 4), s = Math.max(0, day(y + "-01-01")), e = Math.min(X.n - 1, day(y + "-12-31")), xs = Array.from({ length: e - s + 1 }, (_, i) => s + i), ys = xs.map((d) => val(d, cell));
      box.replaceChildren(el("p", {}, X.vars[S.wx].text), el("div", { class: "big" }, num(val(S.day, cell), 1)), el("p", { class: "soft" }, `${date(S.day)}, cell ${X.lat[cell]} N, ${X.lon[cell]} E`),
        line(xs, ys, (k) => `${num(ys[k], 1)}, ${date(xs[k])}`, BLUE, ["01", "04", "07", "10"].map((m) => [day(`${y}-${m}-01`), `${MONTHS[m - 1].slice(0, 3)} ${y}`]).filter((t) => t[0] >= s && t[0] <= e)),
        small("Map colours"), el("div", { class: "bar", style: `background:linear-gradient(90deg,${META.seq.map((c, i) => `${c} ${i * 20}% ${i * 20 + 20}%`).join()})` }),
        el("div", { class: "ends" }, el("span", {}, num(lim[0])), el("span", {}, `${num(lim[1])}${S.wx === "rh_pct" ? "" : " and more"}`)));
    };
    const input = el("input", { type: "date", min: X.day0, max: date(X.n - 1), value: date(S.day), onchange: () => { const d = input.value ? day(input.value) : -1; if (d >= 0 && d < X.n) { S.day = d; draw(); } } });
    const step = (k) => { S.day = Math.min(X.n - 1, Math.max(0, S.day + k)); input.value = date(S.day); draw(); };
    side.append(el("h1", {}, "Daily weather"),
      el("div", { class: "row" }, select("Variable", Object.keys(X.vars).map((k) => [k, NAME[k]]), S.wx, async (v) => { S.wx = v; await load(); draw(); }), el("label", { class: "field" }, "Day", input)),
      el("div", { class: "row" }, button("Day before", () => step(-1)), button("Day after", () => step(1))), box, small("Click a square of the map to change the curve. Values are rounded to 256 steps on this page only."), basePick());
    map.fitBounds(HOME);
    await load();
    if (current !== "Weather") return;
    cells = X.lat.map((v, i) => L.rectangle([[v - 0.05, X.lon[i] - 0.05], [v + 0.05, X.lon[i] + 0.05]], { fillOpacity: 0.75 }).on("click", () => { cell = i; draw(); }).addTo(layer));
    draw();
  },

  "Map layers"() {
    const box = el("div", { class: "stack" }), when = el("div", { class: "row" });
    let opacity = 0.9, pic;
    const draw = () => {
      const k = S.layer, m = META.monthly.includes(k), l = META.layers[k];
      layer.clearLayers();
      when.style.display = m ? "" : "none";
      pic = L.imageOverlay(m ? `r/${S.month}/${k}.png` : `r/static/${k}.png`, m ? META.box_small : META.box, { opacity, pane: "pics", className: "px" }).addTo(layer);
      box.replaceChildren(el("p", {}, l.text), el("div", { class: "bar", style: `background:linear-gradient(90deg,${(l.signed ? META.div : META.seq).join()})` }),
        el("div", { class: "ends" }, el("span", {}, num(l.lim[0], 2)), el("span", {}, num(l.lim[1], 2))));
    };
    const [y0, m0] = S.month.split("_");
    when.append(select("Year", [...new Set(META.months.map((m) => m.slice(0, 4)))], y0, (v) => { S.month = v + S.month.slice(4); draw(); }),
      select("Month", [4, 5, 6, 7, 8, 9].map((m) => ["0" + m, MONTHS[m - 1]]), m0, (v) => { S.month = S.month.slice(0, 5) + v; draw(); }));
    const s = el("select", { onchange: () => { S.layer = s.value; draw(); } }, [["Fixed layers", META.static], ["Monthly layers", META.monthly]].map(([t, v]) =>
      el("optgroup", { label: t }, v.map((k) => el("option", { value: k, selected: k === S.layer }, k)))));
    side.append(el("h1", {}, "Map layers"), el("label", { class: "field" }, "Layer", s), when, box, slider("Layer visibility", opacity, (v) => { opacity = v; pic.setOpacity(v); }), basePick(),
      small("Monthly layers are drawn here at about 1 km; the files hold 250 m. A layer keeps the same colours in every month. The lowest and highest 1 % share the end colours."));
    map.fitBounds(HOME);
    draw();
  },

  "Samples and scores"() {
    const box = el("div", {});
    const NAME = { rf: "Random Forest", xgb: "XGBoost", mlp: "MLP", past_fire_density: "Fire history", weather_only_rf: "Weather only", month_only: "Month only",
      fwi: "Fire Weather Index", climatology: "Fire history", climatology_x_fwi: "Fire history × FWI", additive: "Additive model", xgb_no_history: "XGBoost without fire history" };
    const draw = () => {
      layer.clearLayers();
      const n = [0, 0];
      SAMPLES.year.forEach((y, i) => {
        if (y !== +S.samples) return;
        const f = SAMPLES.label[i];
        n[f]++;
        L.circleMarker([SAMPLES.lat[i], SAMPLES.lon[i]], { radius: 5, color: "#fff", weight: 1, fillColor: f ? FIRE : BLUE, fillOpacity: 0.9 }).bindTooltip(`${f ? "Fire" : "No fire"}, ${MONTHS[SAMPLES.month[i] - 1]}`).addTo(layer);
      });
      box.replaceChildren(facts({ Fire: num(n[1]), "No fire": num(n[0]) }));
    };
    const table = (t, metric) => {
      const r = META.scores[t], rows = r.metric.map((_, i) => i).filter((i) => r.metric[i] === metric && r.variant[i] === "full" && r.mean[i] != null).sort((a, b) => r.mean[b] - r.mean[a]);
      return el("div", { class: "scroll" }, el("table", {}, el("tr", {}, ["Model", "Score", "From", "To"].map((x) => el("th", {}, x))),
        rows.map((i) => el("tr", {}, [NAME[r.scorer[i]] || r.scorer[i], num(r.mean[i], 3), num(r.lo[i], 3), num(r.hi[i], 3)].map((x) => el("td", {}, x))))));
    };
    const block = (title, t, m) => [small(title), table(t, m)];
    side.append(el("h1", {}, "Samples and scores"), select("Samples of the year", [...new Set(SAMPLES.year)].sort(), S.samples, (v) => { S.samples = v; draw(); }), box,
      key([[FIRE, "Fire", "dot"], [BLUE, "No fire", "dot"]]), basePick(), small("AUC: 0.5 is chance, 1 is perfect. From and to: 95 % interval."),
      el("h2", {}, "Monthly models"), ...block("Which place burns in a given month (AUC)", "forward", "within_month_auc"), ...block("Share of fires in the 10 % of the area ranked highest", "forward", "capture_top10"),
      el("h2", {}, "Daily models"), ...block("Which place burns on a given day (AUC)", "daily", "where_auc"), ...block("Which day a place burns (AUC)", "daily", "when_auc"), ...block("Share of fires in the 5 % ranked highest", "daily", "capture_top5"));
    map.fitBounds(HOME);
    draw();
  },

  Files() {
    const size = (b) => b > 1e9 ? num(b / 1e9, 1) + " GB" : b > 1e6 ? num(b / 1e6) + " MB" : num(Math.max(1, b / 1e3)) + " KB";
    const tab = (o) => {
      const k = Object.keys(o);
      return el("div", { class: "scroll" }, el("table", {}, el("tr", {}, k.map((x) => el("th", {}, x))),
        o[k[0]].map((_, i) => el("tr", {}, k.map((x) => el("td", { class: x === "meaning" ? "wrap" : "" }, o[x][i] == null ? "" : String(o[x][i])))))));
    };
    side.append(el("h1", {}, `${META.files.length} files, ${size(META.files.reduce((a, f) => a + f.bytes, 0))}`), small("Open a table in bold to see its first rows."),
      el("div", {}, META.files.map((f) => {
        const t = META.tables[f.name], text = [el("span", {}, f.name), el("span", { class: "soft" }, (t ? num(t.rows) + " rows, " : "") + size(f.bytes))];
        return t ? el("details", {}, el("summary", { class: "file" }, text), tab(t.head)) : el("div", { class: "file" }, text);
      })),
      el("h2", {}, "What each column means"), tab(META.dictionary),
      el("h2", {}, "README.md, the text of the data card"), el("div", { class: "readme" }, META.readme.split("\n").map((l) => el("div", { dir: "auto" }, l || " "))));
  },
};

let current = "";
function show(name) {
  current = name;
  layer.clearLayers();
  side.replaceChildren();
  say({}, "");
  side.scrollTop = 0;
  document.body.classList.toggle("wide", name === "Checks" || name === "Files");
  [...$("#nav").children].forEach((b) => { if (b.textContent === name) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current"); });
  map.invalidateSize({ animate: false });
  VIEWS[name]();
  try { history.replaceState(null, "", "#" + encodeURIComponent(name)); } catch { /* opened as a file */ }
}
$("#mark").setAttribute("d", window.MARK);
$("#version").textContent = `Data review, version ${META.version}`;
$("#nav").append(...Object.keys(VIEWS).map((v) => el("button", { onclick: () => show(v) }, v)));
setBase("esri");
const first = decodeURIComponent(location.hash.slice(1));
show(VIEWS[first] ? first : "Checks");
