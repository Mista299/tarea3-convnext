// Slide 13 - Resultados: matriz de confusión y métricas por clase
const C = require("./_common.js");
const { DATA } = require("./_data.js");

const slideConfig = { type: "content", index: 13, title: "Resultados" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Resultados  ·  prueba funcional",
    title: "Qué aprendió la red: confusión y métricas por clase",
    num: 13,
    section: "Bloque 03 · Implementación y resultados"
  });

  // ---- Matriz de confusión ------------------------------------------------ //
  slide.addImage({
    path: C.img("figures/07_confusion.png"),
    x: 0.42, y: 1.10, w: 3.55, h: 3.03,
    altText: "Matriz de confusión normalizada del conjunto de prueba"
  });
  slide.addText("Matriz de confusión (normalizada por fila)", {
    x: 0.42, y: 4.16, w: 3.55, h: 0.24, margin: 0,
    fontSize: 9, fontFace: C.FONT_B, color: C.MUTED, align: "center"
  });

  // ---- Metricas por clase ------------------------------------------------- //
  slide.addImage({
    path: C.img("figures/08_clases.png"),
    x: 4.18, y: 1.10, w: 5.4, h: 2.90,
    altText: "Precision, recall y F1 por clase"
  });

  // ---- Hallazgos ---------------------------------------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 4.18, y: 4.08, w: 5.4, h: 0.62, fill: { color: C.SOFT }, line: { width: 0 }
  });
  const conf = DATA.topConfusions || [];
  const confTxt = conf.length
    ? "Errores típicos: " + conf.map((c) => `${c.true} -> ${c.predicted}`).join("  ·  ")
    : "Errores típicos: pares semánticamente cercanos (gato/perro, automovil/camioneta).";
  slide.addText(confTxt, {
    x: 4.34, y: 4.08, w: 5.1, h: 0.62, margin: 0,
    fontSize: 9.5, fontFace: C.FONT_B, color: C.INK, valign: "middle"
  });

  // ---- KPI lateral -------------------------------------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 4.50, w: 3.55, h: 0.48, fill: { color: theme.secondary }, line: { width: 0 }
  });
  slide.addText([
    { text: "Exactitud en test: ", options: { color: "FFFFFF" } },
    { text: DATA.testAcc + " %", options: { color: theme.light, bold: true } },
    { text: "   ·   Macro-F1: ", options: { color: "FFFFFF" } },
    { text: DATA.macroF1 + " %", options: { color: theme.light, bold: true } }
  ], {
    x: C.M + 0.14, y: 4.50, w: 3.3, h: 0.48, margin: 0,
    fontSize: 10, fontFace: C.FONT_B, valign: "middle"
  });

  slide.addText(
    "Evaluación sobre las 10 000 imágenes de prueba, con el checkpoint de mejor validación.",
    { x: 4.18, y: 4.78, w: 5.4, h: 0.24, margin: 0, fontSize: 8.5,
      fontFace: C.FONT_B, color: C.MUTED, italic: true }
  );

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-13-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
