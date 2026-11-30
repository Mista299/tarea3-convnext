// Slide 10 - Divisor bloque 03
const C = require("./_common.js");

const slideConfig = { type: "section", index: 10, title: "Bloque 03 - Implementación" };

function createSlide(pres, theme) {
  return C.dividerSlide(pres, theme, {
    num: "03",
    kicker: "Bloque 3 de 3  ·  Persona 3",
    title: "Implementación, entrenamiento y resultados",
    intro: "El modelo en PyTorch, la receta de optimización aplicada sobre CIFAR-10, "
          + "las métricas obtenidas y una prueba funcional con mapas de saliencia.",
    page: 10
  });
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-10-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
