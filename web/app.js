/* Frontend de la demostracion de ConvNeXt (vanilla JS, sin dependencias). */

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, txt) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt !== undefined) n.textContent = txt;
  return n;
};

let STATS = null;

/* --------------------------------------------------------------------- */
/*  Carga de datos                                                       */
/* --------------------------------------------------------------------- */
async function load() {
  STATS = await (await fetch("/api/stats")).json();
  renderChips();
  renderConfusion();
  renderPerClass();
  renderNotes();
  renderCharts();
  renderProtocol();
  renderCompare();
  loadSamples();
}

function humanTime(s) {
  if (!s) return "—";
  const m = Math.round(s / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}

/* --------------------------------------------------------------------- */
/*  KPIs de la cabecera                                                  */
/* --------------------------------------------------------------------- */
function renderChips() {
  const k = STATS.kpi || {};
  const chips = [
    ["Exactitud en test", k.test_acc != null ? `${k.test_acc.toFixed(2)} %` : "—"],
    ["Macro-F1", k.macro_f1 != null ? `${k.macro_f1.toFixed(2)} %` : "—"],
    ["Épocas", k.epochs ?? "—"],
    ["Imágenes de train", k.train_size ? k.train_size.toLocaleString("es") : "—"],
    ["Tiempo en CPU", humanTime(k.time_s)],
    ["Parámetros", k.params_M ? `${k.params_M.toFixed(2)} M` : "—"]
  ];
  const box = $("#chips");
  box.innerHTML = "";
  for (const [label, val] of chips) {
    const c = el("div", "chip");
    c.append(el("b", null, String(val)), el("span", null, label));
    box.append(c);
  }
}

/* --------------------------------------------------------------------- */
/*  Matriz de confusion                                                  */
/* --------------------------------------------------------------------- */
function renderConfusion() {
  const cm = STATS.confusion;
  const wrap = $("#confusion");
  wrap.innerHTML = "";
  if (!cm) return;
  const classes = STATS.classes;
  const n = classes.length;
  wrap.style.gridTemplateColumns = `74px repeat(${n}, minmax(26px, 1fr))`;

  // esquina + nombres de las clases predichas (columnas)
  wrap.append(el("div", "head", ""));
  for (const c of classes) {
    const h = el("div", "head", c);
    h.title = `Clase predicha: ${c}`;
    wrap.append(h);
  }

  // una fila por clase real: etiqueta + celdas
  for (let i = 0; i < n; i++) {
    const lbl = el("div", "lbl", classes[i]);
    lbl.title = `Clase real: ${classes[i]}`;
    wrap.append(lbl);
    for (let j = 0; j < n; j++) {
      const v = cm[i][j] / Math.max(1, cm[i].reduce((a, b) => a + b, 0)) * 100;
      const cell = el("div", "cell" + (i === j ? " diag" : ""));
      cell.style.background = i === j
        ? `rgba(42,157,143,${(0.30 + 0.70 * (v / 100)).toFixed(2)})`
        : heatColor(v);
      cell.textContent = v >= 5 ? Math.round(v) : "";
      cell.title = `${classes[i]} → ${classes[j]}: ${cm[i][j]} imágenes (${v.toFixed(1)} %)`;
      wrap.append(cell);
    }
  }
}

function heatColor(v) {
  const t = Math.min(1, v / 60);
  const r = Math.round(238 + (27 - 238) * t);
  const g = Math.round(244 + (127 - 244) * t);
  const b = Math.round(242 + (111 - 242) * t);
  return `rgb(${r},${g},${b})`;
}

/* --------------------------------------------------------------------- */
/*  Metricas por clase                                                   */
/* --------------------------------------------------------------------- */
function renderPerClass() {
  const pc = STATS.per_class;
  const box = $("#perclass");
  box.innerHTML = "";
  if (!pc) return;

  const legend = el("div", "pc-legend");
  legend.innerHTML =
    `<span><i style="background:#2A9D8F"></i>precisión</span>` +
    `<span><i style="background:#E9C46A"></i>exhaustividad</span>` +
    `<span><i style="background:#E76F51"></i>F1</span>`;
  box.append(legend);

  pc.classes.forEach((c, i) => {
    const row = el("div", "pc-row");
    row.append(el("div", "pc-name", c));
    const bars = el("div", "pc-bars");
    for (const [key, val] of [["p", pc.precision[i]], ["r", pc.recall[i]], ["f", pc.f1[i]]]) {
      const b = el("div", `pc-bar ${key}`);
      const i2 = el("i");
      i2.style.width = `${Math.max(0, Math.min(100, val))}%`;
      b.append(i2);
      b.title = `${key === "p" ? "precisión" : key === "r" ? "exhaustividad" : "F1"}: ${val.toFixed(1)} %`;
      bars.append(b);
    }
    row.append(bars);
    box.append(row);
  });
}

/* --------------------------------------------------------------------- */
/*  Notas / hallazgos                                                    */
/* --------------------------------------------------------------------- */
function renderNotes() {
  const box = $("#notes");
  box.innerHTML = "";
  const items = [];
  if (STATS.top_confusions && STATS.top_confusions.length) {
    items.push("Errores más frecuentes (pares semánticamente cercanos): " +
      STATS.top_confusions.slice(0, 3)
        .map(c => `${c.true} → ${c.predicted} (${c.count})`).join("  ·  "));
  }
  items.push("La diagonal de la matriz domina: la red reconoce correctamente " +
    "las 10 clases en su mayoría.");
  items.push("El mapa de saliencia (Grad-CAM) muestra que la decisión se apoya sobre el " +
    "objeto y no sobre el fondo de la imagen.");
  for (const t of items) box.append(el("div", "note-item", t));
}

/* --------------------------------------------------------------------- */
/*  Graficos SVG                                                         */
/* --------------------------------------------------------------------- */
function lineChart(target, series, opts = {}) {
  const { yLabel = "", title = "" } = opts;
  const W = 520, H = 210, P = { l: 44, r: 12, t: 12, b: 28 };
  const host = $(target);
  host.innerHTML = "";
  if (!series.length || !series[0].values.length) return;

  const xs = series[0].values.map((_, i) => i + 1);
  const all = series.flatMap(s => s.values);
  const yMin = opts.yMin != null ? opts.yMin : Math.min(...all);
  const yMax = opts.yMax != null ? opts.yMax : Math.max(...all);
  const pad = (yMax - yMin) * 0.12 || 1;
  const lo = yMin - pad, hi = yMax + pad;

  const X = (v) => P.l + (v - 1) / Math.max(1, xs.length - 1) * (W - P.l - P.r);
  const Y = (v) => H - P.b - (v - lo) / (hi - lo) * (H - P.t - P.b);

  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  // rejilla y ejes
  for (let k = 0; k <= 4; k++) {
    const v = lo + (hi - lo) * k / 4;
    const y = Y(v);
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", P.l); line.setAttribute("x2", W - P.r);
    line.setAttribute("y1", y); line.setAttribute("y2", y);
    line.setAttribute("stroke", "#E4EAEB"); line.setAttribute("stroke-width", "1");
    svg.append(line);
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", P.l - 6); t.setAttribute("y", y + 4);
    t.setAttribute("text-anchor", "end");
    t.setAttribute("font-size", "10"); t.setAttribute("fill", "#6C757D");
    t.textContent = v.toFixed(1);
    svg.append(t);
  }
  xs.filter((_, i) => i % Math.ceil(xs.length / 6) === 0 || i === xs.length - 1)
    .forEach(v => {
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", X(v)); t.setAttribute("y", H - 8);
      t.setAttribute("text-anchor", "middle");
      t.setAttribute("font-size", "10"); t.setAttribute("fill", "#6C757D");
      t.textContent = v;
      svg.append(t);
    });

  for (const s of series) {
    const pts = s.values.map((v, i) => `${X(i + 1)},${Y(v)}`).join(" ");
    const path = document.createElementNS(ns, "polyline");
    path.setAttribute("points", pts);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", s.color);
    path.setAttribute("stroke-width", "2.4");
    if (s.dash) path.setAttribute("stroke-dasharray", "5 4");
    path.setAttribute("stroke-linejoin", "round");
    svg.append(path);
    s.values.forEach((v, i) => {
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", X(i + 1)); c.setAttribute("cy", Y(v));
      c.setAttribute("r", "2.8"); c.setAttribute("fill", s.color);
      const tt = document.createElementNS(ns, "title");
      tt.textContent = `${s.name} · época ${i + 1}: ${v.toFixed(2)}`;
      c.append(tt);
      svg.append(c);
    });
  }
  host.append(svg);

  const leg = el("div", "legend-svg");
  for (const s of series) {
    const item = el("span");
    const i = el("i");
    i.style.background = s.color;
    item.append(i, document.createTextNode(s.name));
    leg.append(item);
  }
  host.append(leg);
}

function renderCharts() {
  const h = STATS.history;
  const hc = STATS.control && STATS.control.history;
  if (!h) return;

  lineChart("#chartLoss", [
    { name: "entrenamiento", color: "#2A9D8F", values: h.train_loss || [] },
    { name: "validación", color: "#E76F51", values: h.val_loss || [], dash: true }
  ], { yMin: 1.0, yMax: 2.4 });

  const accSeries = [
    { name: "entrenamiento", color: "#2A9D8F", values: h.train_acc || [] },
    { name: "validación", color: "#E76F51", values: h.val_acc || [], dash: true }
  ];
  if (hc && hc.val_acc && hc.val_acc.length >= 4) {
    accSeries.push({ name: "control CNN", color: "#F4A261", values: hc.val_acc, dash: true });
  }
  lineChart("#chartAcc", accSeries, { yMin: 10, yMax: 60 });
}

/* --------------------------------------------------------------------- */
/*  Protocolo                                                            */
/* --------------------------------------------------------------------- */
function renderProtocol() {
  const k = STATS.kpi || {};
  const box = $("#protocol");
  box.innerHTML = "";
  const items = [
    ["Imágenes de entrenamiento", (k.train_size || 0).toLocaleString("es"), false],
    ["Épocas", k.epochs ?? "—", false],
    ["Tiempo en CPU compartida", humanTime(k.time_s), true],
    ["Mejor época (validación)", k.best_epoch ?? "—", true],
    ["Parámetros", k.params_M ? `${k.params_M.toFixed(2)} M` : "—", false],
    ["MACs por imagen", k.gmacs_G ? `${(k.gmacs_G * 1000).toFixed(0)} M` : "—", true]
  ];
  for (const [label, val, alt] of items) {
    const d = el("div", "proto" + (alt ? " alt" : ""));
    d.append(el("b", null, String(val)), el("span", null, label));
    box.append(d);
  }
}

/* --------------------------------------------------------------------- */
/*  Comparacion con el control                                           */
/* --------------------------------------------------------------------- */
function renderCompare() {
  const k = STATS.kpi || {};
  const c = STATS.control || {};
  const ep = STATS.common_epoch;
  const h = STATS.history, hc = c.history;
  const accA = ep && h ? h.val_acc[ep - 1] : null;
  const accB = ep && hc ? hc.val_acc[ep - 1] : null;

  const box = $("#compare");
  box.innerHTML = "";

  const mk = (title, rows) => {
    const card = el("div", "cmp");
    card.append(el("h4", null, title));
    for (const [label, a, b, fmt] of rows) {
      const row = el("div", "cmp-row");
      row.append(el("div", "cmp-label", label));
      const max = Math.max(a || 0, b || 0) || 1;
      const ba = el("div", "cmp-bar a");
      const ia = el("i"); ia.style.width = `${(a / max) * 100}%`;
      const sa = el("span", null, fmt(a));
      ba.append(ia, sa);
      const bb = el("div", "cmp-bar b");
      const ib = el("i"); ib.style.width = `${(b / max) * 100}%`;
      const sb = el("span", null, fmt(b));
      bb.append(ib, sb);
      row.append(ba, bb);
      card.append(row);
    }
    const names = el("div", "cmp-name");
    names.innerHTML = `<span style="color:#2A9D8F">▬</span> ConvNeXt &nbsp;&nbsp;
                        <span style="color:#E76F51">▬</span> Control CNN clásico`;
    card.append(names);
    return card;
  };

  const pct = (v) => (v == null ? "—" : `${v.toFixed(1)} %`);
  box.append(mk(`Exactitud de validación (época ${ep || "—"})`, [
    ["misma lr, mismos datos", accA, accB, pct]
  ]));
  box.append(mk("Parámetros entrenables", [
    ["millones", k.params_M, c.params_M, (v) => (v == null ? "—" : `${v.toFixed(1)} M`)]
  ]));
  box.append(mk("Costo computacional", [
    ["MACs por imagen (M)", k.gmacs_G ? k.gmacs_G * 1000 : null,
      c.gmacs_G ? c.gmacs_G * 1000 : null, (v) => (v == null ? "—" : `${v.toFixed(0)} M`)]
  ]));

  const notes = $("#compareNotes");
  notes.innerHTML = "";
  const items = [
    "Mismo macro-arquitectura (mismas etapas, canales y resolución): lo único que cambia es el bloque.",
    "El bloque clásico necesita el doble de parámetros y más del doble del cómputo para la misma forma.",
    "El control además sobreajusta antes: con el doble de parámetros y sin LayerScale ni DropPath, "
      + "su validación se hunde entre las épocas 3 y 6."
  ];
  for (const t of items) notes.append(el("div", "note-item", t));
}

/* --------------------------------------------------------------------- */
/*  Demo: imagenes de muestra y prediccion                              */
/* --------------------------------------------------------------------- */
const SAMPLE_IDX = [2201, 5305, 7411, 4749, 0, 3, 8, 15, 2, 6, 12, 9];

async function loadSamples() {
  const row = $("#samples");
  row.innerHTML = "";
  for (const idx of SAMPLE_IDX) {
    try {
      const r = await fetch(`/api/sample?index=${idx}`);
      const data = await r.json();
      const b = el("button", "sample");
      b.title = `#${idx} · real: ${data.true_label} · predicho: ${data.prediction}`;
      const img = el("img");
      img.src = data.preview;
      b.append(img);
      b.onclick = () => {
        row.querySelectorAll(".sample").forEach(s => s.classList.remove("active"));
        b.classList.add("active");
        showResult(data);
      };
      row.append(b);
    } catch (e) { /* sin muestra */ }
  }
}

function showResult(data) {
  $("#resultEmpty").hidden = true;
  const prev = $("#preview"), cam = $("#cam");
  prev.src = data.preview;
  prev.hidden = false;
  if (data.cam) { cam.src = data.cam; cam.hidden = !$("#showCam").checked; }
  else cam.hidden = true;

  $("#pred").textContent = data.prediction;
  const meta = $("#predMeta");
  meta.innerHTML = `confianza <b>${(data.confidence * 100).toFixed(1)} %</b> · `
    + `${data.time_ms} ms`
    + (data.true_label ? ` · real: <b>${data.true_label}</b>${data.correct ? " ✓" : " ✗"}` : "");
  meta.style.color = data.true_label && !data.correct ? "#E76F51" : "";

  const box = $("#probs");
  box.innerHTML = "";
  data.top.forEach((t, i) => {
    const row = el("div", "prob-row" + (i === 0 ? " top" : ""));
    row.append(el("div", "prob-name", t.label));
    const track = el("div", "prob-track");
    const fill = el("div", "prob-fill");
    fill.style.width = "0%";
    track.append(fill);
    row.append(track, el("div", "prob-val", `${(t.prob * 100).toFixed(1)} %`));
    box.append(row);
    requestAnimationFrame(() => { fill.style.width = `${(t.prob * 100).toFixed(1)}%`; });
  });
}

function readFile(file) {
  const reader = new FileReader();
  reader.onload = () => predict(reader.result);
  reader.readAsDataURL(file);
}

async function predict(dataUrl) {
  try {
    const r = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl })
    });
    const data = await r.json();
    if (data.error) throw new Error(data.error);
    showResult(data);
  } catch (e) {
    $("#predMeta").textContent = `Error: ${e.message}`;
  }
}

/* --------------------------------------------------------------------- */
document.addEventListener("DOMContentLoaded", () => {
  const drop = $("#drop"), file = $("#file");
  drop.onclick = () => file.click();
  file.onchange = () => file.files[0] && readFile(file.files[0]);

  ["dragenter", "dragover"].forEach(ev =>
    drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev =>
    drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => {
    const f = e.dataTransfer.files[0];
    if (f) readFile(f);
  });

  $("#showCam").onchange = () => {
    const cam = $("#cam");
    cam.hidden = !$("#showCam").checked || !cam.src;
  };

  load();
});
