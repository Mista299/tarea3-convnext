// Compila la presentacion completa.
const pptxgen = require("pptxgenjs");
const C = require("./_common.js");

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.author = "Equipo 03";
pres.company = "Universidad de Antioquia - Procesamiento digital de imágenes";
pres.title = "ConvNeXt: la convolucion que aprendio de los Transformers";
pres.subject = "Tarea 3 - ConvNeXt: anatomia, implementación y resultados";

const theme = C.THEME;

for (let i = 1; i <= 15; i++) {
  const num = String(i).padStart(2, "0");
  const mod = require(`./slide-${num}.js`);
  mod.createSlide(pres, theme);
}

const out = process.argv[2] || "./output/ConvNeXt_Tarea3.pptx";
pres.writeFile({ fileName: out }).then(() => console.log("Presentacion escrita en", out));
