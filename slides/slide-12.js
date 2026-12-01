// Slide 12 - Curvas de entrenamiento
const C = require("./_common.js");
const { DATA } = require("./_data.js");

const slideConfig = { type: "content", index: 12, title: "Curvas de entrenamiento" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Entrenamiento  ·  curvas de aprendizaje",
    title: "La red aprende: cómo evolucionaron la pérdida y la exactitud",
    num: 12,
    section: "Bloque 03 · Implementación y resultados"
  });

  slide.addImage({
    path: C.img("figures/06_curvas.png"),
    x: 0.42, y: 1.16, w: 6.05, h: 2.15,
    altText: "Curvas de pérdida y exactitud de entrenamiento y validación"
  });

  // ---- Lectura de las curvas ---------------------------------------------- //
  const lecturas = [
    ["Pérdida", "Baja de forma sostenida en train y validación: el optimizador está aprendiendo, no se estanca."],
    ["Generalización", "Train y validación siguen trayectorias paralelas: no hay sobreajuste marcado."],
    ["LR coseno", "El decaimiento coseno de la tasa de aprendizaje reduce el error final del modelo."]
  ];
  let y = 1.20;
  for (const [t, d] of lecturas) {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: 6.62, y: y, w: 2.88, h: 0.76, fill: { color: C.SOFT }, line: { width: 0 }
    });
    slide.addShape(pres.shapes.RECTANGLE, {
      x: 6.62, y: y, w: 0.06, h: 0.76, fill: { color: theme.secondary }, line: { width: 0 }
    });
    slide.addText(t, {
      x: 6.78, y: y + 0.05, w: 2.6, h: 0.24, margin: 0,
      fontSize: 11, fontFace: C.FONT_H, color: theme.primary, bold: true
    });
    slide.addText(d, {
      x: 6.78, y: y + 0.28, w: 2.62, h: 0.44, margin: 0,
      fontSize: 9, fontFace: C.FONT_B, color: C.MUTED
    });
    y += 0.84;
  }

  // ---- Ficha de resultados del entrenamiento ------------------------------ //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 3.76, w: 9.0, h: 1.16, fill: { color: theme.primary }, line: { width: 0 }
  });

  const kpis = [
    ["Exactitud en test", DATA.testAcc + " %", "10 000 imágenes de prueba"],
    ["Macro-F1", DATA.macroF1 + " %", "promedio de las 10 clases"],
    ["Mejor época", String(DATA.bestEpoch) + " de " + DATA.epochsDone, "seleccionada con validación"],
    ["Tiempo de entrenamiento", DATA.trainTime, DATA.epochsDone + " épocas · " + DATA.trainSize.toString().replace(/\B(?=(\d{3})+(?!\d))/g, " ") + " imágenes · CPU"]
  ];
  let x = C.M + 0.28;
  for (const [t, v, d] of kpis) {
    slide.addText(v, {
      x, y: 3.86, w: 2.05, h: 0.44, margin: 0,
      fontSize: 21, fontFace: C.FONT_H, color: theme.light, bold: true
    });
    slide.addText(t.toUpperCase(), {
      x, y: 4.30, w: 2.05, h: 0.24, margin: 0,
      fontSize: 8.5, fontFace: C.FONT_B, color: "FFFFFF", bold: true, charSpacing: 0.6
    });
    slide.addText(d, {
      x, y: 4.54, w: 2.05, h: 0.3, margin: 0,
      fontSize: 8, fontFace: C.FONT_B, color: "FFFFFF"
    });
    x += 2.16;
  }

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-12-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
