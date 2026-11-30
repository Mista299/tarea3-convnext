// Slide 2 - Agenda (3 bloques / 3 personas)
const C = require("./_common.js");

const slideConfig = { type: "toc", index: 2, title: "Agenda" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Cómo se expone",
    title: "Agenda: tres bloques, tres personas, diez minutos",
    num: 2,
    section: "ConvNeXt · Tarea 3 · Procesamiento digital de imágenes"
  });

  const bloques = [
    {
      n: "01", t: "Contexto: por qué una CNN tipo Transformer",
      d: "El problema que ResNet dejó abierto y cómo ConvNeXt lo resuelve.",
      p: "Persona 1", t2: "3 min"
    },
    {
      n: "02", t: "Anatomía: cada capa del modelo",
      d: "Del patchify a la cabeza: bloques, normalización, MLP y LayerScale.",
      p: "Persona 2", t2: "3 min"
    },
    {
      n: "03", t: "Implementación, entrenamiento y resultados",
      d: "Código, receta de optimización, métricas y prueba funcional.",
      p: "Persona 3", t2: "4 min"
    }
  ];

  let y = 1.28;
  for (const b of bloques) {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: C.M, y: y, w: 9.0, h: 1.16, fill: { color: C.SOFT },
      line: { color: C.SOFT, width: 0 }
    });
    // numero grande
    slide.addText(b.n, {
      x: C.M + 0.22, y: y + 0.16, w: 0.95, h: 0.85, margin: 0,
      fontSize: 40, fontFace: C.FONT_H, color: theme.light, bold: true, valign: "middle"
    });
    slide.addText(b.t, {
      x: C.M + 1.25, y: y + 0.20, w: 5.3, h: 0.34, margin: 0,
      fontSize: 16, fontFace: C.FONT_H, color: theme.primary, bold: true
    });
    slide.addText(b.d, {
      x: C.M + 1.25, y: y + 0.56, w: 5.3, h: 0.42, margin: 0,
      fontSize: 11.5, fontFace: C.FONT_B, color: C.MUTED
    });
    // responsable
    slide.addText(b.p, {
      x: C.M + 6.75, y: y + 0.28, w: 1.5, h: 0.28, margin: 0,
      fontSize: 11.5, fontFace: C.FONT_B, color: theme.secondary, bold: true, align: "right"
    });
    slide.addText(b.t2, {
      x: C.M + 6.75, y: y + 0.58, w: 1.5, h: 0.28, margin: 0,
      fontSize: 10.5, fontFace: C.FONT_B, color: C.MUTED, align: "right"
    });
    y += 1.30;
  }

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-02-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
