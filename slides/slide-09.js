// Slide 9 - Tabla capa por capa (Punto 1 de la tarea)
const C = require("./_common.js");

const slideConfig = { type: "content", index: 9, title: "Cada capa, una por una" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Anatomía  ·  inventario de capas",
    title: "Cada capa del modelo, con su forma y su función",
    num: 9,
    section: null
  });

  const cab = ["#", "Capa / operador", "Entrada -> Salida", "Params", "Qué aporta"];
  const filas = [
    ["1", "Patchify: Conv 4x4, stride 4", "3x32x32 -> 64x8x8", "3 136", "Convierte la imagen en parches (tokens)"],
    ["2", "LayerNorm (stem)", "64x8x8", "128", "Normaliza cada posición por sus canales"],
    ["3", "Depthwise Conv 7x7 (groups=C)", "64x8x8 -> 64x8x8", "3 200", "Mezcla espacial; C² parámetros, no C²k²"],
    ["4", "LayerNorm (bloque)", "64x8x8", "128", "Estandariza la entrada de la MLP"],
    ["5", "MLP: Linear 64->256, GELU, 256->64", "64x8x8", "16 576", "Mezcla de canales, como en el Transformer"],
    ["6", "LayerScale (gamma, 64 valores)", "64x8x8", "64", "Escala la rama residual (init 1e-6)"],
    ["7", "Suma residual  x + gamma f(x)", "-> 64x8x8", "0", "Flujo de gradiente estable en profundidad"],
    ["8", "Downsample: LN + Conv 2x2 s2", "64x8x8 -> 128x4x4", "33 024", "Resolución /2 y canales x2"],
    ["9", "Etapa 3: 9 bloques", "256x2x2", "4 852 224", "La etapa con más parámetros de la red"],
    ["10", "Cabeza: LN + GAP + Linear(512->10)", "512x1x1 -> 10", "6 154", "Pooling global y clasificador"]
  ];

  const tabla = [
    cab.map((t) => ({
      text: t,
      options: { bold: true, color: "FFFFFF", fill: { color: theme.primary }, fontSize: 9.5 }
    })),
    ...filas.map((f, i) => f.map((c, j) => ({
      text: c,
      options: {
        fill: { color: i % 2 === 0 ? "FFFFFF" : C.SOFT },
        color: j === 3 ? theme.accent : C.INK,
        bold: j === 3 || j === 1,
        fontSize: 9,
        align: (j === 0 || j === 3) ? "center" : "left"
      }
    })))
  ];

  slide.addTable(tabla, {
    x: C.M, y: 1.16, w: 9.0,
    colW: [0.32, 2.62, 1.72, 0.98, 3.36],
    rowH: 0.30,
    border: { pt: 0.75, color: C.LINE },
    fontFace: C.FONT_B,
    valign: "middle",
    margin: [2, 5, 2, 5]
  });

  // ---- Total -------------------------------------------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 4.62, w: 9.0, h: 0.42, fill: { color: theme.primary }, line: { width: 0 }
  });
  slide.addText("Total", {
    x: C.M + 0.1, y: 4.62, w: 2.0, h: 0.42, margin: 0,
    fontSize: 10, fontFace: C.FONT_B, color: theme.light, bold: true, valign: "middle"
  });
  slide.addText("12 210 122 parámetros  (12,21 M)", {
    x: C.M + 2.1, y: 4.62, w: 3.0, h: 0.42, margin: 0,
    fontSize: 10, fontFace: C.FONT_B, color: "FFFFFF", bold: true, valign: "middle"
  });
  slide.addText("Versión oficial para ImageNet (ConvNeXt-Tiny, 224×224): 28,6 M parámetros y 4,5 GFLOPs", {
    x: C.M + 5.2, y: 4.62, w: 3.7, h: 0.42, margin: 0,
    fontSize: 9, fontFace: C.FONT_B, color: "FFFFFF", align: "right", valign: "middle"
  });

  slide.addText(
    "Formas y parámetros calculados sobre el modelo implementado (scripts/layer_table.py). "
    + "El MLP usa ratio 4 en las etapas 3-4 y 2 en las etapas 1-2.",
    { x: C.M, y: 5.10, w: 8.6, h: 0.26, margin: 0, fontSize: 8.5,
      fontFace: C.FONT_B, color: C.MUTED, italic: true }
  );

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-09-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
