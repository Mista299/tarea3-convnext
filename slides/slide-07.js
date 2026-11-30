// Slide 7 - Arquitectura general
const C = require("./_common.js");

const slideConfig = { type: "content", index: 7, title: "Arquitectura general" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Anatomía  ·  panorama",
    title: "Del parche a la clase: cómo fluye el tensor",
    num: 7,
    section: "Bloque 02 · Anatomia"
  });

  slide.addImage({
    path: C.img("figures/01_arquitectura.png"),
    x: 0.42, y: 1.14, w: 9.16, h: 2.57,
    altText: "Diagrama de la macro-arquitectura de ConvNeXt con las cuatro etapas"
  });

  // ---- Fichas de las cuatro etapas ---------------------------------------- //
  const etapas = [
    ["Etapa 1", "3 bloques", "64 ch", "8x8", theme.secondary],
    ["Etapa 2", "3 bloques", "128 ch", "4x4", theme.secondary],
    ["Etapa 3", "9 bloques", "256 ch", "2x2", theme.accent],
    ["Etapa 4", "3 bloques", "512 ch", "1x1", theme.primary]
  ];
  let x = C.M;
  for (const [nom, prof, ch, res, col] of etapas) {
    slide.addShape(pres.shapes.RECTANGLE, {
      x, y: 3.80, w: 2.16, h: 0.92, fill: { color: C.SOFT }, line: { width: 0 }
    });
    slide.addShape(pres.shapes.RECTANGLE, {
      x, y: 3.80, w: 2.16, h: 0.06, fill: { color: col }, line: { width: 0 }
    });
    slide.addText(nom, {
      x: x + 0.12, y: 3.94, w: 1.9, h: 0.26, margin: 0,
      fontSize: 12, fontFace: C.FONT_H, color: theme.primary, bold: true
    });
    slide.addText(`${prof}  ·  ${ch}  ·  ${res}`, {
      x: x + 0.12, y: 4.24, w: 1.9, h: 0.24, margin: 0,
      fontSize: 9.5, fontFace: C.FONT_B, color: C.MUTED
    });
    x += 2.26;
  }

  slide.addText(
    "18 bloques ConvNeXt en total (3 + 3 + 9 + 3). El 60 % de los parámetros se concentran "
    + "en la etapa 3, donde la MLP opera sobre 256 canales.",
    { x: C.M, y: 4.76, w: 9.0, h: 0.26, margin: 0, fontSize: 9.5,
      fontFace: C.FONT_B, color: C.MUTED, italic: true }
  );

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-07-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
