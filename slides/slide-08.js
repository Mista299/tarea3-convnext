// Slide 8 - El bloque ConvNeXt en detalle
const C = require("./_common.js");

const slideConfig = { type: "content", index: 8, title: "El bloque ConvNeXt" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Anatomía  ·  la unidad repetida",
    title: "Dentro del bloque ConvNeXt: seis pasos, un residuo",
    num: 8,
    section: "Bloque 02 · Anatomia"
  });

  slide.addImage({
    path: C.img("figures/02_bloque.png"),
    x: 0.42, y: 1.14, w: 9.16, h: 2.62,
    altText: "Diagrama del bloque ConvNeXt: depthwise conv, layernorm, MLP, GELU, LayerScale y conexion residual"
  });

  const ideas = [
    ["1", "Mezcla espacial", "Depthwise Conv 7x7", "Cada canal se procesa solo: C² parámetros en vez de C²k².", theme.primary],
    ["2", "Normalización", "LayerNorm", "Media y varianza por canal: estable con batch pequeño.", theme.secondary],
    ["3", "Mezcla de canales", "Linear - GELU - Linear", "La MLP del Transformer, con ratio 4 (2 en las etapas 1-2).", theme.accent],
    ["4", "Control del residuo", "LayerScale (gamma)", "Multiplica la rama residual por un vector entrenable (init 1e-6).", theme.light]
  ];

  let x = C.M;
  for (const [n, tit, op, d, col] of ideas) {
    slide.addShape(pres.shapes.RECTANGLE, {
      x, y: 3.84, w: 2.16, h: 0.92, fill: { color: C.SOFT }, line: { width: 0 }
    });
    slide.addShape(pres.shapes.OVAL, {
      x: x + 0.1, y: 3.93, w: 0.28, h: 0.28, fill: { color: col }, line: { width: 0 }
    });
    slide.addText(n, {
      x: x + 0.1, y: 3.93, w: 0.28, h: 0.28, margin: 0,
      fontSize: 10.5, fontFace: C.FONT_B, color: "FFFFFF", bold: true,
      align: "center", valign: "middle"
    });
    slide.addText(tit, {
      x: x + 0.44, y: 3.94, w: 1.64, h: 0.26, margin: 0,
      fontSize: 10.5, fontFace: C.FONT_H, color: theme.primary, bold: true
    });
    slide.addText(op, {
      x: x + 0.1, y: 4.25, w: 1.98, h: 0.22, margin: 0,
      fontSize: 8.5, fontFace: C.FONT_M, color: col, bold: true
    });
    slide.addText(d, {
      x: x + 0.1, y: 4.46, w: 1.98, h: 0.28, margin: 0,
      fontSize: 8, fontFace: C.FONT_B, color: C.MUTED
    });
    x += 2.26;
  }

  slide.addText(
    "Además: DropPath (stochastic depth) sobre la rama principal, que regulariza "
    + "y escala de 0 a 0,1 a lo largo de la profundidad.",
    { x: C.M, y: 4.80, w: 9.0, h: 0.26, margin: 0, fontSize: 9.5,
      fontFace: C.FONT_B, color: C.MUTED, italic: true }
  );

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-08-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
