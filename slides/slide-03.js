// Slide 3 - Divisor bloque 01
const C = require("./_common.js");

const slideConfig = { type: "section", index: 3, title: "Bloque 01 - Contexto" };

function createSlide(pres, theme) {
  return C.dividerSlide(pres, theme, {
    num: "01",
    kicker: "Bloque 1 de 3  ·  Persona 1",
    title: "Por qué una CNN tipo Transformer",
    intro: "La autoatención ganó la visión por computer, pero a un precio computacional alto. "
          + "ConvNeXt demuestra que se puede recuperar esa calidad con convoluciones.",
    page: 3
  });
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-03-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
