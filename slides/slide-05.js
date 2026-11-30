// Slide 5 - La familia de modelos y donde queda ConvNeXt
const C = require("./_common.js");

const slideConfig = { type: "content", index: 5, title: "La familia de modelos" };

function createSlide(pres, theme) {
  const slide = C.contentSlide(pres, theme, {
    kicker: "Contexto  ·  dónde encaja",
    title: "ConvNeXt dentro de la familia de modelos de visión",
    num: 5,
    section: "Bloque 01 · Contexto"
  });

  // ---- Tabla de la familia ------------------------------------------------ //
  const header = ["Modelo", "Año", "Bloque clave", "Aplicación principal"];
  const rows = [
    ["ResNet", "2015", "Bloques residuales", "Visión en general"],
    ["EfficientNet", "2019", "Escalamiento compuesto", "Visión móvil"],
    ["ViT", "2020", "Transformer para visión", "Clasificación"],
    ["Swin Transformer", "2021", "Ventanas jerárquicas", "Detección y segmentación"],
    ["ConvNeXt", "2022", "CNN con diseño de Transformer", "Visión avanzada"]
  ];

  const tabla = [
    header.map((t) => ({
      text: t,
      options: { bold: true, color: "FFFFFF", fill: { color: theme.primary }, fontSize: 10.5 }
    })),
    ...rows.map((r, i) => {
      const nuestra = i === rows.length - 1;
      const bg = nuestra ? "E3F2EF" : (i % 2 === 0 ? "FFFFFF" : C.SOFT);
      return r.map((c, j) => ({
        text: c,
        options: {
          color: nuestra ? theme.primary : C.INK,
          bold: nuestra,
          fill: { color: bg },
          fontSize: 10.5,
          align: j === 1 ? "center" : "left"
        }
      }));
    })
  ];

  slide.addTable(tabla, {
    x: C.M, y: 1.25, w: 5.45,
    colW: [1.32, 0.62, 1.95, 1.56],
    rowH: 0.34,
    border: { pt: 0.75, color: C.LINE },
    fontFace: C.FONT_B,
    valign: "middle",
    margin: [3, 6, 3, 6]
  });

  // ---- Panel derecho: comparación con el mismo presupuesto ---------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 6.2, y: 1.25, w: 3.3, h: 2.62, fill: { color: C.SOFT }, line: { width: 0 }
  });
  slide.addText("Mismo presupuesto, mejor resultado", {
    x: 6.38, y: 1.38, w: 3.0, h: 0.3, margin: 0,
    fontSize: 12.5, fontFace: C.FONT_H, color: theme.primary, bold: true
  });
  slide.addText("Top-1 en ImageNet-1K", {
    x: 6.38, y: 1.66, w: 3.0, h: 0.24, margin: 0,
    fontSize: 9.5, fontFace: C.FONT_B, color: C.MUTED
  });

  slide.addChart(pres.charts.BAR, [{
    name: "Top-1 (%)",
    labels: ["ResNet-50", "Swin-T", "ConvNeXt-T"],
    values: [80.4, 81.3, 82.1]
  }], {
    x: 6.32, y: 1.90, w: 3.1, h: 1.62,
    barDir: "bar", barGapWidthPct: 55,
    chartColors: ["9AA8AD", theme.secondary, theme.accent],
    chartArea: { fill: { color: C.SOFT } },
    plotArea: { fill: { color: C.SOFT } },
    catAxisLabelColor: C.INK, catAxisLabelFontSize: 9, catAxisLabelFontFace: C.FONT_B,
    valAxisLabelColor: C.MUTED, valAxisLabelFontSize: 8, valAxisLabelFontFace: C.FONT_B,
    valAxisMinVal: 76, valAxisMaxVal: 84, valAxisMajorUnit: 2,
    valGridLine: { color: "D8E0E2", size: 0.5 },
    catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: theme.primary,
    dataLabelFontSize: 9, dataLabelFontFace: C.FONT_B, dataLabelFormatCode: "0.0",
    showLegend: false
  });

  // ---- Franja de conclusiones -------------------------------------------- //
  slide.addShape(pres.shapes.RECTANGLE, {
    x: C.M, y: 3.22, w: 5.45, h: 0.65, fill: { color: theme.secondary }, line: { width: 0 }
  });
  slide.addText(
    "ConvNeXt no inventa una arquitectura nueva: reescribe el bloque clásico "
    + "con piezas ya validadas en el Transformer.",
    { x: C.M + 0.18, y: 3.22, w: 5.1, h: 0.65, margin: 0, fontSize: 11,
      fontFace: C.FONT_B, color: "FFFFFF", valign: "middle" }
  );

  slide.addText([
    { text: "Comparación justa: ", options: { bold: true, color: theme.primary } },
    { text: "las tres redes se entrenaron con la misma receta en el paper "
          + "(Liu et al., CVPR 2022, Tabla 1). ResNet-50: 25,6 M / 4,1 GFLOPs; "
          + "Swin-T: 28,3 M / 4,5 GFLOPs; ConvNeXt-Tiny: 28,6 M / 4,5 GFLOPs.",
      options: { color: C.MUTED } }
  ], {
    x: C.M, y: 3.98, w: 5.45, h: 0.85, margin: 0, fontSize: 9.5, fontFace: C.FONT_B
  });

  slide.addText("Fuente: Liu et al., \"A ConvNet for the 2020s\", CVPR 2022 (Tabla 1)", {
    x: 6.2, y: 3.98, w: 3.3, h: 0.3, margin: 0,
    fontSize: 8, fontFace: C.FONT_B, color: C.MUTED, italic: true
  });

  return slide;
}

if (require.main === module) {
  const pptxgen = require("pptxgenjs");
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  createSlide(pres, C.THEME);
  pres.writeFile({ fileName: "slide-05-preview.pptx" });
}

module.exports = { createSlide, slideConfig };
