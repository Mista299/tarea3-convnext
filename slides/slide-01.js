// Slide 1 - Portada
const C = require("./_common.js");

const slideConfig = { type: "cover", index: 1, title: "ConvNeXt" };

function createSlide(pres, theme) {
  const slide = pres.addSlide();
  slide.background = { color: theme.bg };

  // Franja decorativa superior
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: C.W, h: 0.16, fill: { color: theme.primary }, line: { width: 0 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 3.2, h: 0.16, fill: { color: theme.accent }, line: { width: 0 }
  });

  slide.addText("TAREA 3  ·  PROCESAMIENTO DIGITAL DE IMÁGENES", {
    x: 0.6, y: 0.52, w: 6.6, h: 0.3, margin: 0,
    fontSize: 11, fontFace: C.FONT_B, color: theme.secondary, bold: true, charSpacing: 1.6
  });

  slide.addText("ConvNeXt", {
    x: 0.55, y: 0.85, w: 6.6, h: 0.95, margin: 0,
    fontSize: 54, fontFace: C.FONT_H, color: theme.primary, bold: true
  });

  slide.addText("La convolución que aprendió de los Transformers", {
    x: 0.6, y: 1.82, w: 7.2, h: 0.42, margin: 0,
    fontSize: 20, fontFace: C.FONT_H, color: theme.secondary
  });

  slide.addText(
    "Anatomía de cada capa  ·  Implementación desde cero en PyTorch  ·  Entrenamiento y prueba funcional en CIFAR-10",
    { x: 0.6, y: 2.30, w: 8.8, h: 0.32, margin: 0, fontSize: 12.5, fontFace: C.FONT_B, color: C.MUTED }
  );

  // Metadatos (esquina superior derecha)
  slide.addText([
    { text: "Equipo 03", options: { breakLine: true, bold: true, color: theme.primary } },
    { text: "1 de diciembre de 2026", options: { color: C.MUTED } }
  ], {
    x: 7.6, y: 0.52, w: 1.9, h: 0.6, margin: 0, fontSize: 10.5, fontFace: C.FONT_B,
    align: "right", lineSpacing: 14
  });

  // Diagrama de arquitectura como base visual
  slide.addImage({
    path: C.img("figures/01_arquitectura.png"),
    x: 0.42, y: 2.76, w: 9.16, h: 2.57,
    altText: "Diagrama de la macro-arquitectura de ConvNeXt"
  });

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-01-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
