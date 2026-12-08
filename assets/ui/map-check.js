/* Blind check of the vegetation map: one picture, one question. The page never receives the map class. */
"use strict";
const $ = (s) => document.querySelector(s);
const ANSWERS = [
  ["dense_trees", "Many trees", "Trees cover more than half of the square"],
  ["open_trees", "Some trees", "Scattered trees, with bushes or ground between them"],
  ["bushes", "Bushes", "Low dark dots or patches, almost no trees"],
  ["open_land", "Grass, bare ground or rock", "Almost no trees or bushes, not ploughed"],
  ["orchard", "Orchard", "Round trees in regular rows, clean soil between them"],
  ["field", "Field", "Ploughed or sown, straight edges"],
  ["other", "Building, road or water", ""],
  ["unknown", "I can't tell", "Blurred, cloud or unclear"],
];
const store = "chehili-map-check-" + SAMPLE.id;
let done = {};
try { done = JSON.parse(localStorage.getItem(store)) || {}; } catch { /* a private window starts empty */ }
let at = Math.max(0, SAMPLE.points.findIndex((p) => !done[p[0]]));
$("#mark").setAttribute("d", window.MARK);

const map = L.map("map", { maxZoom: 20, zoomControl: true });
L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
  { maxZoom: 20, maxNativeZoom: 18, attribution: "Imagery: Esri, Maxar, Earthstar Geographics" }).addTo(map);
L.control.scale({ imperial: false }).addTo(map);
const square = L.polygon([], { color: "#fff", weight: 3, fill: false, interactive: false }).addTo(map);

function show() {
  const n = SAMPLE.points.length, k = SAMPLE.points.filter((p) => done[p[0]]).length;
  const [id, corners] = SAMPLE.points[at];
  square.setLatLngs(corners);
  map.setView(square.getBounds().getCenter(), 19, { animate: false });
  const c = square.getBounds().getCenter();
  $("#google").href = `https://www.google.com/maps/@?api=1&map_action=map&center=${c.lat},${c.lng}&zoom=19&basemap=satellite`;
  $("#count").textContent = `Point ${at + 1} of ${n}, ${k} done`;
  $("#bar").value = k / n;
  $("#back").disabled = at === 0;
  document.querySelectorAll("#answers .btn").forEach((b) => b.setAttribute("aria-pressed", done[id] === b.value));
}
function answer(v) {
  done[SAMPLE.points[at][0]] = v;
  try { localStorage.setItem(store, JSON.stringify(done)); } catch { /* still saved by the button */ }
  if (at < SAMPLE.points.length - 1) at += 1;
  show();
}
ANSWERS.forEach(([v, title, text], i) => {
  const b = document.createElement("button");
  b.className = "btn secondary";
  b.value = v;
  b.innerHTML = `<kbd>${i + 1}</kbd><span><b>${title}</b><small>${text}</small></span>`;
  b.onclick = () => answer(v);
  $("#answers").append(b);
});
$("#back").onclick = () => { at = Math.max(0, at - 1); show(); };
$("#save").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["id,answer\n" + Object.entries(done).map((x) => x.join(",")).join("\n") + "\n"], { type: "text/csv" }));
  a.download = `answers-${SAMPLE.id}.csv`;
  a.click();
};
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (ANSWERS[+e.key - 1]) answer(ANSWERS[+e.key - 1][0]);
  else if (e.key === "Backspace") { e.preventDefault(); $("#back").click(); }
});
show();
