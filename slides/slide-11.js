// Slide 11 - Implementación y receta de entrenamiento
const C = require("./_common.js");
const { DATA } = require("./_data.js");

const slideConfig = { type: "content", index: 11, title: "Implementación" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Implementación  ·  datos y receta",
    title: "Cómo lo entrenamos: datos, optimizador y calendario",
    num: 11,
    section: null
  });
  slide.addImage({
    path: C.img("figures/05_pipeline.png"),
    x: 0.42, y: 1.06, w: 9.16, h: 2.30,
    altText: "Pipeline de datos y de entrenamiento"
  });

  // ---- Panel: datos ------------------------------------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 3.44, w: 4.4, h: 1.02, fill: { color: C.SOFT }, line: { width: 0 }
  });
  slide.addText("Datos", {
    x: C.M + 0.16, y: 3.50, w: 4.0, h: 0.24, margin: 0,
    fontSize: 11.5, fontFace: C.FONT_H, color: theme.primary, bold: true
  });
  slide.addText([
    { text: "CIFAR-10 (no MNIST, vetado en la enunciación)", options: { bullet: true, breakLine: true } },
    { text: "5 000 de validación y 10 000 de test (intactos)", options: { bullet: true, breakLine: true } },
    { text: "Recorte con relleno + volteo horizontal + RandAugment", options: { bullet: true } }
  ], {
    x: C.M + 0.16, y: 3.74, w: 4.12, h: 0.68, margin: 0,
    fontSize: 9, fontFace: C.FONT_B, color: C.INK, paraSpaceAfter: 1
  });

  // ---- Panel: receta ------------------------------------------------------ //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.1, y: 3.44, w: 4.4, h: 1.02, fill: { color: C.SOFT }, line: { width: 0 }
  });
  slide.addText("Receta de optimización", {
    x: 5.26, y: 3.50, w: 4.0, h: 0.24, margin: 0,
    fontSize: 11.5, fontFace: C.FONT_H, color: theme.primary, bold: true
  });
  slide.addText([
    { text: "AdamW, lr 4e-3, weight decay 0,05 (sin decaimiento en bias y gamma)", options: { bullet: true, breakLine: true } },
    { text: "Cosine annealing con warmup · label smoothing 0,1", options: { bullet: true, breakLine: true } },
    { text: "DropPath 0,1 · LayerScale 1e-6 · batch 128", options: { bullet: true } }
  ], {
    x: 5.26, y: 3.74, w: 4.12, h: 0.68, margin: 0,
    fontSize: 9, fontFace: C.FONT_B, color: C.INK, paraSpaceAfter: 1
  });

  // ---- Franja: protocolo real de entrenamiento ---------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 4.54, w: 9.0, h: 0.50, fill: { color: theme.primary }, line: { width: 0 }
  });
  const protocolo = [
    ["Imágenes de entrenamiento", String(DATA.trainSize).replace(/\B(?=(\d{3})+(?!\d))/g, " "), 0.72],
    ["Épocas", String(DATA.epochsDone), 3.55],
    ["Tiempo de entrenamiento (CPU compartida)", DATA.trainTime, 6.38]
  ];
  for (const [t, v, x0] of protocolo) {
    slide.addText(v, {
      x: x0, y: 4.56, w: 2.6, h: 0.26, margin: 0,
      fontSize: 14, fontFace: C.FONT_H, color: theme.light, bold: true, valign: "middle"
    });
    slide.addText(t.toUpperCase(), {
      x: x0, y: 4.80, w: 2.85, h: 0.20, margin: 0,
      fontSize: 7.5, fontFace: C.FONT_B, color: "FFFFFF", bold: true, charSpacing: 0.5
    });
  }

  slide.addText("Código: src/model.py (arquitectura) · src/data.py (datos) · src/train.py (entrenamiento) · src/evaluate.py (prueba funcional)", {
    x: C.M, y: 5.08, w: 8.6, h: 0.24, margin: 0,
    fontSize: 8, fontFace: C.FONT_M, color: C.MUTED
  });

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-11-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
