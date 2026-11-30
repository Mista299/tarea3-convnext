// Slide 6 - Divisor bloque 02
const C = require("./_common.js");

const slideConfig = { type: "section", index: 6, title: "Bloque 02 - Anatomia" };

function createSlide(pres, theme) {
  return C.dividerSlide(pres, theme, {
    num: "02",
    kicker: "Bloque 2 de 3  ·  Persona 2",
    title: "Anatomía: cada capa del modelo",
    intro: "Recorremos la red en orden: stem, cuatro etapas de bloques ConvNeXt, "
          + "downsampling y cabeza de clasificación. Con formas y parámetros exactos.",
    page: 6
  });
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-06-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
