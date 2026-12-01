// Slide 15 - Comparación con el control, conclusiones y referencias
const C = require("./_common.js");
const { DATA } = require("./_data.js");

const slideConfig = { type: "content", index: 15, title: "Comparación y conclusiones" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Cierre  ·  comparación y conclusiones",
    title: "ConvNeXt frente al control: qué aporta cada pieza",
    num: 15,
    section: "ConvNeXt · Tarea 3 · Procesamiento digital de imágenes"
  });

  // ---- Grafico comparativo ------------------------------------------------ //
  slide.addImage({
    path: C.img("figures/10_comparativa.png"),
    x: 0.42, y: 1.08, w: 5.6, h: 1.55,
    altText: "Comparación de exactitud, parámetros y costo entre ConvNeXt y el control CNN"
  });

  // ---- Conclusiones ------------------------------------------------------- //
  const comp = DATA.commonEpoch
    ? "En la epoca " + DATA.commonEpoch + " (misma tasa de aprendizaje y mismos datos para los dos), "
      + "ConvNeXt alcanza "
      + (DATA.nextAccAtCommon !== null ? Number(DATA.nextAccAtCommon).toFixed(1).replace(".", ",") : "—")
      + " % de exactitud de validación frente al " + DATA.cnnAcc + " % del control."
    : "ConvNeXt alcanza " + DATA.testAcc + " % de exactitud en test con 12,21 M parámetros "
      + "y 0,035 GMACs por imagen.";

  const cons = [
    comp + " Además, el bloque de ConvNeXt es más eficiente: el control necesita el "
      + "doble de parámetros (" + DATA.cnnParamsM + " M) y más del doble del costo "
      + "computacional (" + DATA.cnnGmacsG + " GMACs).",
    "El resultado final sobre el conjunto de prueba es " + DATA.testAcc + " % de exactitud "
      + "y " + DATA.macroF1 + " de macro-F1, con " + DATA.epochsDone + " épocas sobre "
      + DATA.trainSize.toString().replace(/\B(?=(\d{3})+(?!\d))/g, " ") + " imágenes "
      + "(" + DATA.trainTime + " de CPU compartida).",
    "Los errores se concentran en pares semánticamente cercanos, que es lo esperable "
      + "en un calendario de entrenamiento corto."
  ];
  let y = 2.72;
  for (const t of cons) {
    slide.addShape(pres.shapes.OVAL, {
      x: 0.48, y: y + 0.05, w: 0.14, h: 0.14, fill: { color: theme.accent }, line: { width: 0 }
    });
    slide.addText(t, {
      x: 0.72, y: y - 0.06, w: 5.3, h: 0.6, margin: 0,
      fontSize: 10, fontFace: C.FONT_B, color: C.INK
    });
    y += 0.62;
  }

  // ---- Nota metodologica -------------------------------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.42, y: 4.56, w: 5.6, h: 0.52, fill: { color: C.SOFT }, line: { width: 0 }
  });
  slide.addText(
    "Mismo protocolo: mismas imágenes, mismo optimizador, mismo calendario. El control usa "
    + "lr 1e-3 (red con BatchNorm) y ConvNeXt lr 4e-3 (receta del paper); se comparan en la "
    + "última época completada por ambos.",
    { x: 0.56, y: 4.56, w: 5.35, h: 0.52, margin: 0, fontSize: 8,
      fontFace: C.FONT_B, color: C.MUTED, valign: "middle" }
  );

  // ---- Referencias -------------------------------------------------------- //
  slide.addText("REFERENCIAS", {
    x: 6.22, y: 1.12, w: 3.3, h: 0.22, margin: 0,
    fontSize: 8.5, fontFace: C.FONT_B, color: theme.secondary, bold: true, charSpacing: 1
  });
  slide.addText([
    { text: "Liu, Y. et al. (2022). A ConvNet for the 2020s. CVPR 2022. arXiv:2201.03545.", options: { breakLine: true } },
    { text: "He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR 2016.", options: { breakLine: true } },
    { text: "Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS 2017.", options: { breakLine: true } },
    { text: "Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. (MNIST: no usado en esta entrega).", options: {} }
  ], {
    x: 6.22, y: 1.36, w: 3.3, h: 1.35, margin: 0,
    fontSize: 8, fontFace: C.FONT_B, color: C.MUTED, lineSpacing: 11
  });

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 6.22, y: 2.86, w: 3.28, h: 0.92, fill: { color: theme.primary }, line: { width: 0 }
  });
  slide.addText("Conclusiones", {
    x: 6.42, y: 2.96, w: 2.9, h: 0.28, margin: 0,
    fontSize: 12, fontFace: C.FONT_H, color: theme.light, bold: true
  });
  slide.addText(
    "Una CNN con el bloque de un Transformer es más precisa y más barata que "
    + "una CNN clásica: la respuesta de ConvNeXt sigue vigente.",
    { x: 6.42, y: 3.22, w: 2.9, h: 0.5, margin: 0, fontSize: 8.5,
      fontFace: C.FONT_B, color: "FFFFFF" }
  );

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 6.22, y: 3.94, w: 3.28, h: 0.72, fill: { color: theme.secondary }, line: { width: 0 }
  });
  slide.addText("Gracias", {
    x: 6.22, y: 4.00, w: 3.28, h: 0.34, margin: 0,
    fontSize: 16, fontFace: C.FONT_H, color: "FFFFFF", bold: true, align: "center"
  });
  slide.addText("Equipo 03  ·  Preguntas", {
    x: 6.22, y: 4.34, w: 3.28, h: 0.26, margin: 0,
    fontSize: 9.5, fontFace: C.FONT_B, color: "FFFFFF", align: "center"
  });

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-15-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
