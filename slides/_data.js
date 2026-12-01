/**
 * Carga de resultados del entrenamiento para incrustarlos en las diapositivas.
 * Si un archivo aún no existe, se usan valores de respaldo para que la
 * presentacion se pueda compilar en cualquier momento.
 */
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");

function readJson(rel) {
  try {
    return JSON.parse(fs.readFileSync(path.join(ROOT, rel), "utf-8"));
  } catch (e) {
    return null;
  }
}

const evalRes = readJson("results/evaluation.json");
const sumNext = readJson("results/convnext_cifar/summary.json");
const sumCnn = readJson("results/cnn_block_cifar/summary.json");
const histNext = readJson("results/convnext_cifar/history.json");
const histCnn = readJson("results/cnn_block_cifar/history.json");

/** Ultima epoca completada por AMBOS modelos (comparacion justa: mismo LR, mismos datos). */
function commonEpoch() {
  if (!histNext || !histCnn) return 0;
  const a = (histNext.val_acc || []).length;
  const b = (histCnn.val_acc || []).length;
  if (!a || !b) return 0;
  return Math.min(a, b);
}

const N_COMMON = commonEpoch();
const valAt = (hist, ep) =>
  hist && hist.val_acc && hist.val_acc.length >= ep ? hist.val_acc[ep - 1] : null;

const fmt = (v, dec = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(dec).replace(".", ",");

/** Tiempo de entrenamiento en formato legible (h + min). */
function humanTime(seconds) {
  if (!seconds) return "—";
  const m = Math.round(seconds / 60);
  if (m < 60) return `${m} min`;
  return `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}

const DATA = {
  ready: !!evalRes,

  // --- métricas principales (nuestro experimento) ---
  testAcc: evalRes ? fmt(evalRes.accuracy) : "—",
  testAccRaw: evalRes ? evalRes.accuracy : null,
  macroF1: evalRes ? fmt(evalRes.macro_f1) : "—",
  nTest: evalRes ? evalRes.n_test : 10000,
  confMatrix: evalRes ? evalRes.confusion_matrix : null,
  perClass: evalRes ? evalRes.per_class : null,
  topConfusions: evalRes ? evalRes.top_confusions.slice(0, 3) : [],

  // --- entrenamiento ---
  epochsDone: sumNext ? sumNext.epochs
    : (histNext && histNext.train_loss ? histNext.train_loss.length : 0),
  trainSize: sumNext ? sumNext.train_size : 20000,
  trainTime: humanTime(sumNext ? sumNext.total_time_s : 0),
  trainTimeShort: sumNext ? `${Math.round(sumNext.total_time_s / 60)} min` : "—",
  bestEpoch: sumNext ? sumNext.best_epoch : "—",
  paramsM: sumNext ? fmt(sumNext.params_M) : "12,21",
  gmacsG: sumNext ? fmt(sumNext.gmacs_G, 3) : "0,035",

  // --- control CNN (comparacion en la ultima epoca comun) ---
  cnnAcc: N_COMMON ? fmt(valAt(histCnn, N_COMMON)) : (sumCnn ? fmt(sumCnn.test_acc) : "—"),
  cnnAccRaw: N_COMMON ? valAt(histCnn, N_COMMON) : (sumCnn ? sumCnn.test_acc : null),
  nextAccAtCommon: N_COMMON ? valAt(histNext, N_COMMON) : null,
  commonEpoch: N_COMMON,
  cnnParamsM: sumCnn ? fmt(sumCnn.params_M) : "24,36",
  cnnGmacsG: sumCnn ? fmt(sumCnn.gmacs_G, 3) : "0,082",
  cnnEpochs: histCnn && histCnn.val_acc ? histCnn.val_acc.length : (sumCnn ? sumCnn.epochs : 0),
  cnnTime: sumCnn ? `${Math.round(sumCnn.total_time_s / 60)} min` : "—",

  histNext,
  histCnn
};

module.exports = { DATA, readJson, fmt };
