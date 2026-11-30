// Slide 4 - Contexto: los cuatro cambios de diseño
const C = require("./_common.js");

const slideConfig = { type: "content", index: 4, title: "Los cuatro cambios de diseño" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Contexto  ·  el problema",
    title: "Una CNN con el diseño interno de un Transformer",
    num: 4,
    section: "Bloque 01 · Contexto"
  });

  // Columna izquierda: idea central
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 1.22, w: 3.05, h: 3.62, fill: { color: theme.primary },
    line: { width: 0 }
  });
  slide.addText("La pregunta", {
    x: C.M + 0.22, y: 1.42, w: 2.6, h: 0.3, margin: 0,
    fontSize: 12, fontFace: C.FONT_B, color: theme.light, bold: true, charSpacing: 1
  });
  slide.addText(
    "¿Y si una CNN, con el bloque de un Transformer, supera a la CNN clásica "
    + "y iguala a los Transformers?",
    { x: C.M + 0.22, y: 1.74, w: 2.62, h: 1.05, margin: 0, fontSize: 15.5,
      fontFace: C.FONT_H, color: "FFFFFF", bold: true }
  );
  slide.addText(
    "Liu et al., CVPR 2022: la respuesta es sí. ConvNeXt-Tiny alcanza 82,1 % "
    + "en ImageNet-1K con 28,6 M parámetros y 4,5 GFLOPs, superando a Swin-T "
    + "(81,3%) con el mismo costo.",
    { x: C.M + 0.22, y: 2.92, w: 2.62, h: 1.75, margin: 0, fontSize: 10.5,
      fontFace: C.FONT_B, color: "FFFFFF" }
  );

  // Columna derecha: diagrama de cambios
  slide.addImage({
    path: C.img("figures/03_cambios.png"),
    x: 3.72, y: 1.28, w: 5.78, h: 1.61,
    altText: "Comparación de los cuatro cambios de diseño entre CNN clásica y ConvNeXt"
  });

  // Lectura de los cambios
  const notas = [
    ["LayerNorm", "en lugar de BatchNorm: normaliza por canal, no por batch (estable con batches pequeños)"],
    ["GELU", "en lugar de ReLU: transición suave, mejor propagación del gradiente"],
    ["DWConv 7x7", "en lugar de Conv 3x3: campo receptivo amplio con solo C² parámetros"],
    ["MLP por canales", "en lugar de Conv densa: la misma idea del bloque del Transformer"]
  ];
  let y = 3.02;
  for (const [t, d] of notas) {
    slide.addShape(pres.shapes.OVAL, {
      x: 3.72, y: y + 0.05, w: 0.14, h: 0.14, fill: { color: theme.accent }, line: { width: 0 }
    });
    slide.addText([
      { text: t + ":  ", options: { bold: true, color: theme.primary } },
      { text: d, options: { color: C.MUTED } }
    ], {
      x: 3.96, y: y - 0.05, w: 5.54, h: 0.44, margin: 0, fontSize: 10.5, fontFace: C.FONT_B
    });
    y += 0.46;
  }

  slide.addText("Fuente: Liu et al., \"A ConvNet for the 2020s\", CVPR 2022", {
    x: 3.72, y: 4.86, w: 5.78, h: 0.24, margin: 0,
    fontSize: 8.5, fontFace: C.FONT_B, color: C.MUTED, italic: true
  });

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-04-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
