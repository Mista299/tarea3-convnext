/**
 * Elementos comunes de la presentacion (tema, tipografia, titulos, badges).
 * Todos los slides usan esta paleta (referencia: design-system.md, paleta 10).
 */

const path = require("path");

const THEME = {
  primary: "264653",   // azul-verde profundo: titulos y bloques oscuros
  secondary: "2A9D8F", // verde azulado: acentos principales
  accent: "E76F51",    // terracota: enfasis y datos clave
  light: "E9C46A",     // ambar: acentos secundarios
  bg: "FFFFFF"         // fondo blanco
};

const ORANGE = "F4A261"; // 5to color de la paleta (uso puntual)
const SOFT = "F5F7F7";   // gris muy claro para tarjetas
const SOFT2 = "EDF1F2";  // gris claro para franjas
const INK = "1B2A30";    // texto principal
const MUTED = "6C757D";  // texto secundario
const LINE = "D8E0E2";   // bordes de tabla

const FONT_H = "Trebuchet MS";
const FONT_B = "Calibri";
const FONT_M = "Consolas";

const W = 10;
const H = 5.625;
const M = 0.5; // margen

/** Badge de numero de pagina (obligatorio salvo en la portada). */
function pageBadge(slide, pres, theme, n) {
  slide.addShape(pres.shapes.OVAL, {
    x: 9.3, y: 5.06, w: 0.42, h: 0.42,
    fill: { color: theme.secondary }, line: { color: theme.secondary, width: 0 }
  });
  slide.addText(String(n), {
    x: 9.3, y: 5.06, w: 0.42, h: 0.42, margin: 0,
    fontSize: 11, fontFace: FONT_B, color: "FFFFFF", bold: true,
    align: "center", valign: "middle"
  });
}

/** Encabezado de slide: antetitulo + titulo (sin lineas de acento debajo). */
function header(slide, theme, kicker, title) {
  slide.addText(kicker.toUpperCase(), {
    x: M, y: 0.26, w: 8.4, h: 0.26, margin: 0,
    fontSize: 10.5, fontFace: FONT_B, color: theme.secondary, bold: true, charSpacing: 1.4
  });
  slide.addText(title, {
    x: M, y: 0.52, w: 8.9, h: 0.52, margin: 0,
    fontSize: 25, fontFace: FONT_H, color: theme.primary, bold: true, fit: "shrink"
  });
}

/** Pie de pagina con el bloque/seccion actual. */
function footer(slide, theme, leftText) {
  slide.addText(leftText, {
    x: M, y: 5.08, w: 6.5, h: 0.3, margin: 0,
    fontSize: 9, fontFace: FONT_B, color: MUTED
  });
}

/** Tarjeta con titulo y texto. */
function card(slide, pres, theme, o) {
  const { x, y, w, h, fill = SOFT, line = null } = o;
  slide.addShape(pres.shapes.RECTANGLE, {
    x, y, w, h, fill: { color: fill },
    line: line ? { color: line, width: 1 } : { color: fill, width: 0 }
  });
}

/** Etiqueta pequena tipo "chip". */
function chip(slide, pres, theme, o) {
  const { x, y, w, h = 0.26, text, fill = theme.secondary, color = "FFFFFF", size = 9 } = o;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.06
  });
  slide.addText(text, {
    x, y, w, h, margin: 0, fontSize: size, fontFace: FONT_B, color, bold: true,
    align: "center", valign: "middle"
  });
}

/** Construye un slide de contenido estandar. */
function contentSlide(pres, theme, { kicker, title, num, section }) {
  const slide = pres.addSlide();
  slide.background = { color: theme.bg };
  header(slide, theme, kicker, title);
  if (num) pageBadge(slide, pres, theme, num);
  if (section) footer(slide, theme, section);
  return slide;
}

/** Slide divisor de seccion: fondo oscuro, numero grande y titulo. */
function dividerSlide(pres, theme, { num, kicker, title, intro, page }) {
  const slide = pres.addSlide();
  slide.background = { color: theme.primary };

  // Bloque de acento a la izquierda
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.34, h: H, fill: { color: theme.accent }, line: { width: 0 }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.34, y: 0, w: 0.1, h: H, fill: { color: theme.secondary }, line: { width: 0 }
  });

  slide.addText(num, {
    x: 0.85, y: 0.85, w: 2.6, h: 1.9, margin: 0,
    fontSize: 96, fontFace: FONT_H, color: theme.secondary, bold: true, valign: "middle"
  });

  slide.addText(kicker.toUpperCase(), {
    x: 3.35, y: 1.28, w: 5.8, h: 0.3, margin: 0,
    fontSize: 11, fontFace: FONT_B, color: theme.light, bold: true, charSpacing: 1.6
  });
  slide.addText(title, {
    x: 3.32, y: 1.58, w: 6.1, h: 0.95, margin: 0,
    fontSize: 32, fontFace: FONT_H, color: "FFFFFF", bold: true, fit: "shrink"
  });
  slide.addText(intro, {
    x: 3.35, y: 2.58, w: 5.9, h: 0.7, margin: 0,
    fontSize: 13, fontFace: FONT_B, color: "FFFFFF"
  });

  // Marca de agua: bloque tecnico a la derecha
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 7.9, y: 3.85, w: 1.6, h: 0.62, fill: { color: theme.secondary },
    line: { width: 0 }
  });
  slide.addText("ConvNeXt", {
    x: 7.9, y: 3.85, w: 1.6, h: 0.62, margin: 0,
    fontSize: 12, fontFace: FONT_H, color: "FFFFFF", bold: true,
    align: "center", valign: "middle"
  });

  if (page) {
    slide.addShape(pres.shapes.OVAL, {
      x: 9.3, y: 5.06, w: 0.42, h: 0.42,
      fill: { color: theme.accent }, line: { color: theme.accent, width: 0 }
    });
    slide.addText(String(page), {
      x: 9.3, y: 5.06, w: 0.42, h: 0.42, margin: 0,
      fontSize: 11, fontFace: FONT_B, color: "FFFFFF", bold: true,
      align: "center", valign: "middle"
    });
  }
  return slide;
}

module.exports = {
  THEME, ORANGE, SOFT, SOFT2, INK, MUTED, LINE,
  FONT_H, FONT_B, FONT_M, W, H, M,
  pageBadge, header, footer, card, chip, contentSlide, dividerSlide,
  img: (rel) => path.join(__dirname, "..", rel)
};
