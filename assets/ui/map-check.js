/* Blind check of the vegetation map: one picture, one question. The page never receives the map class. */
"use strict";
const $ = (s) => document.querySelector(s);
// `at`: example places, chosen on the pictures only, at least 1 km from every point of the check
const ANSWERS = [
  { id: "dense_trees", en: ["Many trees", "Tree crowns cover more than half of the square"], fr: ["Beaucoup d'arbres", "Les arbres couvrent plus de la moitié du carré"],
    at: [[36.72183, 8.72598], [36.6802, 8.73127], [36.77909, 8.77576]] },
  { id: "open_trees", en: ["Some trees", "Tree crowns cover between a tenth and a half"], fr: ["Quelques arbres", "Les arbres couvrent entre un dixième et la moitié"],
    at: [[36.41855, 10.27595], [35.79519, 9.28409], [36.00305, 8.48283]] },
  { id: "dense_bushes", en: ["Thick bushes", "A low green or dark carpet, fine grain, few or no trees"], fr: ["Buissons serrés (maquis)", "Un tapis bas, vert ou sombre, à grain fin, presque sans arbres"],
    at: [[36.46774, 8.96172], [36.37376, 8.89889], [36.40445, 9.04071]] },
  { id: "bushes", en: ["Scattered bushes", "Small low dots with ground between them, few or no trees"], fr: ["Buissons dispersés", "Petits points bas, avec du sol visible entre eux, presque sans arbres"],
    at: [[36.0786, 9.80976], [35.73203, 9.07332], [36.53589, 10.11746]] },
  { id: "open_land", en: ["Grass, bare ground or rock", "Almost no trees or bushes, not farmed"], fr: ["Herbe, sol nu ou rocher", "Presque sans arbres ni buissons, non cultivé"],
    at: [[36.22251, 8.95138], [35.45505, 9.21765]] },
  { id: "orchard", en: ["Orchard", "Olive or fruit trees in regular rows"], fr: ["Verger ou oliveraie", "Arbres plantés en lignes régulières"],
    at: [[36.39969, 10.54482], [36.31385, 9.14671], [35.46759, 9.53378]] },
  { id: "field", en: ["Field", "Ploughed, sown or harvested: lines or straight edges"], fr: ["Champ", "Labouré, semé ou moissonné : lignes ou bords droits"],
    at: [[37.08504, 9.62637], [36.1479, 8.65017], [36.26693, 8.46105]] },
  { id: "other", en: ["Building, road or water", ""], fr: ["Bâtiment, route ou eau", ""],
    at: [[36.09377, 9.36158]] },
  { id: "unknown", en: ["I can't tell", "Blurred, cloud or unclear"], fr: ["Je ne sais pas", "Flou, nuage ou pas clair"],
    at: [] },
];
const TEXT = {
  en: { question: "What covers most of the white square?", rule: "Look inside the square only. If you hesitate, choose \"I can't tell\".", back: "Back", help: "Examples", google: "Google Maps", save: "Save answers",
    finished: "All done, thank you! Press \"Save answers\" and send the file back.",
    note: "You can stop at any time: answers stay in this browser. \"Save answers\" makes a small file: send it back to the person who gave you this page.",
    title: "How to answer", start: "Start", count: (a, n, k) => `Point ${a} of ${n}, ${k} done`,
    g1: "The white square is 20 m wide. Say what covers most of it, not what is around it.", g2: "Trees have round or pointed crowns, often with a shadow. Bushes are lower and smaller.",
    g3: "One exception: if trees cover at least a tenth of the square, choose a tree answer (or orchard), even with bushes below.", g4: "Please answer alone, without asking anyone. \"I can't tell\" is a good answer.",
    alone: "Answer alone, without help, and do not share your answers with others.",
    who: "Your name (it goes into the file name):", whoPh: "First and last name", whoMissing: "Please write your name first: it goes into the file name.",
    about: "Chehili is an open research project on forest fires in Tunisia. Your answers check and improve a vegetation map used to simulate how fires spread. The project keeps them with your name; tell the person who sent you this page whether you agree to be thanked by name in the published data. You can stop at any time." },
  fr: { question: "Qu'est-ce qui couvre la plus grande partie du carré blanc ?", rule: "Regardez seulement dans le carré. En cas de doute, choisissez « Je ne sais pas ».", back: "Retour", help: "Exemples", google: "Google Maps", save: "Enregistrer",
    finished: "Terminé, merci ! Cliquez sur « Enregistrer » et renvoyez le fichier.",
    note: "Vous pouvez arrêter à tout moment : les réponses restent dans ce navigateur. « Enregistrer » crée un petit fichier : renvoyez-le à la personne qui vous a donné cette page.",
    title: "Comment répondre", start: "Commencer", count: (a, n, k) => `Point ${a} sur ${n}, ${k} faits`,
    g1: "Le carré blanc mesure 20 m de côté. Dites ce qui en couvre la plus grande partie, pas ce qu'il y a autour.", g2: "Les arbres ont une couronne ronde ou pointue, souvent avec une ombre. Les buissons sont plus bas et plus petits.",
    g3: "Une exception : si les arbres couvrent au moins un dixième du carré, choisissez une réponse « arbres » (ou verger), même avec des buissons dessous.", g4: "Répondez seul(e), sans demander à personne. « Je ne sais pas » est une bonne réponse." ,
    alone: "Répondez seul(e), sans aide, et ne montrez pas vos réponses aux autres.",
    who: "Votre nom (il entre dans le nom du fichier) :", whoPh: "Prénom et nom", whoMissing: "Écrivez d'abord votre nom : il entre dans le nom du fichier.",
    about: "Chehili est un projet de recherche ouvert sur les feux de forêt en Tunisie. Vos réponses servent à vérifier et améliorer une carte de la végétation utilisée pour simuler la propagation des feux. Le projet les garde avec votre nom ; dites à la personne qui vous a envoyé cette page si vous acceptez d'être remercié(e) par votre nom dans les données publiées. Vous pouvez arrêter à tout moment." },
};
const TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
const store = "chehili-map-check-" + SAMPLE.id;
const whoKey = store + "-who";
let done = {}, lang = (navigator.language || "").startsWith("fr") ? "fr" : "en";
try { done = JSON.parse(localStorage.getItem(store)) || {}; } catch { /* a private window starts empty */ }
const firstOpen = () => SAMPLE.points.findIndex((p) => !done[p[0]]);
let at = Math.max(0, firstOpen());
$("#mark").setAttribute("d", window.MARK);

const map = L.map("map", { maxZoom: 20, zoomControl: true });
L.tileLayer(TILES, { maxZoom: 20, maxNativeZoom: 18, attribution: "Imagery: Esri, Maxar, Earthstar Geographics" }).addTo(map);
L.control.scale({ imperial: false }).addTo(map);
const square = L.polygon([], { color: "#fff", weight: 3, fill: false, interactive: false }).addTo(map);

function show() {
  const n = SAMPLE.points.length, k = SAMPLE.points.filter((p) => done[p[0]]).length;
  const [id, corners] = SAMPLE.points[at];
  square.setLatLngs(corners);
  const c = square.getBounds().getCenter();
  map.setView(c, 19, { animate: false });
  $("#google").href = `https://www.google.com/maps/@?api=1&map_action=map&center=${c.lat},${c.lng}&zoom=19&basemap=satellite`;
  $("#count").textContent = TEXT[lang].count(at + 1, n, k);
  $("#bar").value = k / n;
  $("#finished").hidden = k < n;
  if (k === n) $("#save").scrollIntoView({ block: "nearest" });
  $("#back").disabled = at === 0;
  document.querySelectorAll("#answers .btn").forEach((b) => b.setAttribute("aria-pressed", done[id] === b.value));
}
function answer(v) {
  done[SAMPLE.points[at][0]] = v;
  try { localStorage.setItem(store, JSON.stringify(done)); } catch { /* still saved by the button */ }
  if (at < SAMPLE.points.length - 1) at += 1;
  else if (firstOpen() >= 0) at = firstOpen();
  show();
}
ANSWERS.forEach((a, i) => {
  const b = document.createElement("button");
  b.className = "btn secondary";
  b.value = a.id;
  b.innerHTML = `<kbd>${i + 1}</kbd><span><b></b><small></small></span>`;
  b.onclick = () => answer(a.id);
  $("#answers").append(b);
  if (!a.at.length) return;
  const e = document.createElement("div");
  e.innerHTML = `<b></b><small></small><div class="pics">${'<div class="pic"></div>'.repeat(a.at.length)}</div>`;
  $("#examples").append(e);
});
function speak(to) {
  lang = document.documentElement.lang = to;
  document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = TEXT[lang][e.dataset.t]; });
  document.querySelectorAll("[data-lang]").forEach((e) => e.setAttribute("aria-pressed", e.dataset.lang === lang));
  $("#who").placeholder = TEXT[lang].whoPh;
  for (const box of ["#answers", "#examples"]) {
    [...$(box).children].forEach((e, i) => ["b", "small"].forEach((t, j) => { e.querySelector(t).textContent = ANSWERS[i][lang][j]; }));
  }
  show();
}
let drawn = false;
function guide() {
  $("#guide").showModal();
  if (drawn) return;
  drawn = true;
  const pics = document.querySelectorAll("#examples .pic");
  ANSWERS.flatMap((a) => a.at).forEach(([lat, lon], i) => {
    const m = L.map(pics[i], { zoomControl: false, attributionControl: false, dragging: false, scrollWheelZoom: false, doubleClickZoom: false,
      boxZoom: false, keyboard: false, touchZoom: false, zoomAnimation: false }).setView([lat, lon], 19);
    L.tileLayer(TILES, { maxZoom: 20, maxNativeZoom: 18 }).addTo(m);
    const h = 10 / 111320, w = h / Math.cos(lat * Math.PI / 180);
    L.rectangle([[lat - h, lon - w], [lat + h, lon + w]], { color: "#fff", weight: 2, fill: false, interactive: false }).addTo(m);
  });
}
document.querySelectorAll("[data-lang]").forEach((e) => { e.onclick = () => speak(e.dataset.lang); });
$("#start").onclick = () => $("#guide").close();
$("#help").onclick = guide;
$("#back").onclick = () => { at = Math.max(0, at - 1); show(); };
try { $("#who").value = localStorage.getItem(whoKey) || ""; } catch { /* private window */ }
$("#who").oninput = () => { try { localStorage.setItem(whoKey, $("#who").value); } catch { /* saved with the file */ } };
$("#save").onclick = () => {
  const who = $("#who").value.trim().normalize("NFKD").replace(/[\u0300-\u036f]/g, "").replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_|_$/g, "");
  if (!who) { alert(TEXT[lang].whoMissing); $("#who").focus(); return; }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["id,answer\n" + Object.entries(done).map((x) => x.join(",")).join("\n") + "\n"], { type: "text/csv" }));
  a.download = `answers-${SAMPLE.id}-${who}.csv`;
  a.click();
};
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || $("#guide").open || e.target.matches("input")) return;
  if (ANSWERS[+e.key - 1]) answer(ANSWERS[+e.key - 1].id);
  else if (e.key === "Backspace") { e.preventDefault(); $("#back").click(); }
});
speak(lang);
guide();
