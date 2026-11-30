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
    x: 0.42, y: 1.10, w: 9.16, h: 2.30,
    altText: "Pipeline de datos y de entrenamiento"
  });

  // ---- Panel: datos ------------------------------------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 3.50, w: 4.4, h: 1.30, fill: { color: C.SOFT }, line: { width: 0 }
  });
  slide.addText("Datos", {
    x: C.M + 0.16, y: 3.58, w: 4.0, h: 0.26, margin: 0,
    fontSize: 12, fontFace: C.FONT_H, color: theme.primary, bold: true
  });
  slide.addText([
    { text: "CIFAR-10 (no MNIST, vetado en la enunciación)", options: { bullet: true, breakLine: true } },
    { text: "45 000 train  ·  5 000 validación  ·  10 000 test", options: { bullet: true, breakLine: true } },
    { text: "De los 45 000 de train se usa un subconjunto de 20 000 (tiempo de CPU)", options: { bullet: true, breakLine: true } },
    { text: "10 clases, imágenes de 32×32", options: { bullet: true, breakLine: true } },
    { text: "Recorte con relleno + volteo horizontal + RandAugment", options: { bullet: true } }
  ], {
    x: C.M + 0.16, y: 3.84, w: 4.1, h: 0.90, margin: 0,
    fontSize: 9.5, fontFace: C.FONT_B, color: C.INK, paraSpaceAfter: 2
  });

  // ---- Panel: receta ------------------------------------------------------ //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 5.1, y: 3.50, w: 4.4, h: 1.30, fill: { color: C.SOFT }, line: { width: 0 }
  });
  slide.addText("Receta de optimización", {
    x: 5.26, y: 3.58, w: 4.0, h: 0.26, margin: 0,
    fontSize: 12, fontFace: C.FONT_H, color: theme.primary, bold: true
  });
  slide.addText([
    { text: "AdamW, lr 4e-3, weight decay 0,05 (sin decaimiento en bias y gamma)", options: { bullet: true, breakLine: true } },
    { text: "Cosine annealing con 1 época de warmup", options: { bullet: true, breakLine: true } },
    { text: "Label smoothing 0,1  ·  DropPath 0,1  ·  LayerScale 1e-6", options: { bullet: true, breakLine: true } },
    { text: `Batch 128  ·  ${DATA.epochsDone} épocas sobre CPU`, options: { bullet: true } }
  ], {
    x: 5.26, y: 3.84, w: 4.1, h: 0.90, margin: 0,
    fontSize: 9.5, fontFace: C.FONT_B, color: C.INK, paraSpaceAfter: 2
  });

  slide.addText("Código: src/model.py (arquitectura) · src/data.py (datos) · src/train.py (entrenamiento) · src/evaluate.py (prueba funcional)", {
    x: C.M, y: 4.86, w: 9.0, h: 0.26, margin: 0,
    fontSize: 8.5, fontFace: C.FONT_M, color: C.MUTED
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
