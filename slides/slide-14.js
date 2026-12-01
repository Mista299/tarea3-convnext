// Slide 14 - Prueba funcional: Grad-CAM y predicciones
const C = require("./_common.js");
const { DATA } = require("./_data.js");

const slideConfig = { type: "content", index: 14, title: "Prueba funcional" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Prueba funcional  ·  interpretabilidad",
    title: "La prueba funcional: qué mira la red para decidir",
    num: 14,
    section: null
  });

  slide.addImage({
    path: C.img("figures/09_gradcam.png"),
    x: 0.42, y: 1.08, w: 6.35, h: 1.80,
    altText: "Mapas de saliencia Grad-CAM sobre imágenes del conjunto de prueba"
  });
  slide.addText(
    "Grad-CAM sobre la etapa 2 (la última con resolución espacial útil en 32×32): "
    + "el mapa de calor marca las zonas que la red usa para decidir. "
    + "Arriba la imagen, abajo el mapa de saliencia superpuesto.",
    { x: 0.42, y: 2.92, w: 6.35, h: 0.40, margin: 0, fontSize: 9.5,
      fontFace: C.FONT_B, color: C.MUTED }
  );

  // ---- Muestra de predicciones -------------------------------------------- //
  slide.addImage({
    path: C.img("figures/11_predicciones.png"),
    x: 0.42, y: 3.38, w: 5.6, h: 1.59,
    altText: "Muestra de predicciones correctas e incorrectas"
  });
  slide.addText("Muestra de predicciones: arriba aciertos, abajo errores", {
    x: 0.42, y: 4.99, w: 5.6, h: 0.22, margin: 0,
    fontSize: 8.5, fontFace: C.FONT_B, color: C.MUTED, align: "center"
  });

  // ---- Panel derecho ------------------------------------------------------ //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 6.95, y: 1.10, w: 2.55, h: 1.72, fill: { color: C.SOFT }, line: { width: 0 }
  });
  slide.addText("Cómo se verifica", {
    x: 7.10, y: 1.20, w: 2.3, h: 0.26, margin: 0,
    fontSize: 11.5, fontFace: C.FONT_H, color: theme.primary, bold: true
  });
  slide.addText([
    { text: "Se recorre el conjunto de prueba completo y se compara cada predicción con su etiqueta.", options: { bullet: true, breakLine: true } },
    { text: "Se reportan accuracy, macro-F1 y métricas por clase.", options: { bullet: true, breakLine: true } },
    { text: "Grad-CAM comprueba que la red se apoya en el objeto y no en el fondo.", options: { bullet: true } }
  ], {
    x: 7.10, y: 1.48, w: 2.3, h: 1.26, margin: 0,
    fontSize: 8.5, fontFace: C.FONT_B, color: C.INK, paraSpaceAfter: 3
  });

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 6.95, y: 2.94, w: 2.55, h: 1.06, fill: { color: theme.primary }, line: { width: 0 }
  });
  slide.addText("Resultado", {
    x: 7.10, y: 3.02, w: 2.3, h: 0.22, margin: 0,
    fontSize: 9, fontFace: C.FONT_B, color: theme.light, bold: true, charSpacing: 0.8
  });
  slide.addText(DATA.testAcc + " %", {
    x: 7.10, y: 3.22, w: 2.3, h: 0.42, margin: 0,
    fontSize: 26, fontFace: C.FONT_H, color: "FFFFFF", bold: true
  });
  slide.addText("de exactitud sobre las 10 000 imágenes de prueba", {
    x: 7.10, y: 3.64, w: 2.3, h: 0.3, margin: 0,
    fontSize: 8.5, fontFace: C.FONT_B, color: "FFFFFF"
  });

  slide.addText("Código: src/evaluate.py · src/visualize.py", {
    x: 6.95, y: 4.16, w: 2.45, h: 0.4, margin: 0,
    fontSize: 8, fontFace: C.FONT_M, color: C.MUTED
  });

  slide.addText("La red responde de forma coherente sobre imágenes que nunca vio en el entrenamiento.", {
    x: 6.95, y: 4.56, w: 2.45, h: 0.46, margin: 0,
    fontSize: 8.5, fontFace: C.FONT_B, color: C.INK, italic: true
  });

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-14-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
