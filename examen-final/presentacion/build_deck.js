// Genera Presentacion_Examen_Final.pptx a partir de ../figuras y ../resultados_seleccion.csv
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
const fs = require("fs");
const path = require("path");

const FIG = path.join(__dirname, "..", "figuras");
const M = JSON.parse(fs.readFileSync(path.join(FIG, "metricas.json"), "utf8"));
const NAVY = "0E2A47", BLUE = "257DE0", ORANGE = "F47230", INK = "191919", GREY = "5F6B7A", LIGHT = "F1F5FA", LINE = "D6DEE8", WHITE = "FFFFFF";
const HEAD = "Cambria", BODY = "Calibri";
const W = 13.333, H = 7.5;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Examen final – Análisis Predictivo – Modelo de valuación de departamentos en CABA";
pres.author = "Kiara Natale";
pres.subject = "Análisis Predictivo · ITBA";

pres.defineSlideMaster({
  title: "CONTENIDO", background: { color: WHITE },
  objects: [
    { text: { text: "Análisis Predictivo · Examen final · Kiara Natale", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontFace: BODY, fontSize: 10, color: GREY, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 1.1, fontFace: HEAD, fontSize: 32, bold: true, color: NAVY, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.55, h: 0.3, fontFace: BODY, fontSize: 10, color: GREY, align: "right" },
});
pres.defineSlideMaster({ title: "OSCURO", background: { color: NAVY } });

async function img(slide, file, x, y, bw, bh, alt) {
  const m = await sharp(path.join(FIG, file)).metadata();
  const r = m.width / m.height; let w = bw, h = bw / r;
  if (h > bh) { h = bh; w = bh * r; }
  slide.addImage({ path: path.join(FIG, file), x: x + (bw - w) / 2, y: y + (bh - h) / 2, w, h, altText: alt });
}
const txt = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, fontFace: BODY, color: INK, margin: 0, valign: "top" }, o));
const card = (s, x, y, w, h, fill = LIGHT) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08 });
function slide(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENIDO" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
const kicker = (s, t, x, y, w) => txt(s, t, { x, y, w, h: 0.3, fontSize: 12, bold: true, color: ORANGE, charSpacing: 2 });
const num = (n) => n.toLocaleString("es-AR");

(async () => {
  // 1 · Portada
  let s = pres.addSlide({ masterName: "OSCURO" });
  txt(s, "EXAMEN FINAL · ANÁLISIS PREDICTIVO · ITBA", { x: 0.8, y: 0.8, w: 9, h: 0.35, fontSize: 13, bold: true, color: ORANGE, charSpacing: 3 });
  txt(s, "¿Cuánto vale este departamento?", { x: 0.8, y: 2.0, w: 7.4, h: 2.2, fontFace: HEAD, fontSize: 48, bold: true, color: WHITE, valign: "middle" });
  txt(s, "Modelo de valuación para detectar propiedades publicadas por debajo de su valor esperado · CABA", { x: 0.8, y: 4.4, w: 7.2, h: 1.0, fontSize: 18, color: "C9D6E6" });
  txt(s, "Kiara Natale · Licenciatura en Analítica Empresarial y Social", { x: 0.8, y: 6.3, w: 8, h: 0.35, fontSize: 14, color: WHITE });
  txt(s, "9 de diciembre de 2026", { x: 0.8, y: 6.7, w: 8, h: 0.3, fontSize: 12, color: "C9D6E6" });
  const stats = [[num(M.n_train + M.n_test), "propiedades en venta modeladas"], ["51", "variables por publicación"], ["17,5 %", "error porcentual medio en test"]];
  stats.forEach(([n, l], i) => {
    const y = 1.55 + i * 1.75;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.9, y, w: 3.7, h: 1.5, fill: { color: "17395E" }, line: { color: "17395E", width: 0 }, rectRadius: 0.1 });
    txt(s, n, { x: 9.15, y: y + 0.15, w: 3.2, h: 0.75, fontFace: HEAD, fontSize: 38, bold: true, color: i === 2 ? ORANGE : WHITE, valign: "middle" });
    txt(s, l, { x: 9.15, y: y + 0.9, w: 3.2, h: 0.45, fontSize: 14, color: "C9D6E6" });
  });
  s.addNotes("(30 s) Buenas. Voy a presentar un modelo que estima cuánto vale un departamento en venta en CABA a partir de su publicación. El caso: un fondo de inversión inmobiliaria que quiere detectar propiedades publicadas por debajo de su valor esperado.");

  // 2 · Caso de negocio
  s = slide("Un fondo necesita saber cuánto vale lo que compra",
    "(1:15) Contexto: el cliente es un fondo que evalúa muchas propiedades a la vez. El modelo no decide la compra: ordena qué publicaciones vale la pena mirar primero. Unidad = una publicación; target = precio publicado en USD; todas las features están disponibles al momento de publicar.");
  txt(s, [{ text: "El problema. ", options: { bold: true } }, { text: "El fondo evalúa muchas propiedades a la vez y necesita un criterio replicable y comparable entre activos para saber si un precio publicado es alto o bajo." }], { x: 0.6, y: 1.8, w: 6.0, h: 1.9, fontSize: 18 });
  txt(s, [{ text: "La propuesta. ", options: { bold: true } }, { text: "Un modelo que estima el precio esperado de cada publicación a partir de sus características. Si el precio publicado está claramente por debajo del esperado, la propiedad pasa a la lista de candidatas a revisar." }], { x: 0.6, y: 3.9, w: 6.0, h: 2.6, fontSize: 18 });
  [["UNIDAD OBSERVACIONAL", "Una publicación de departamento en venta en CABA (Argenprop y Remax)."],
   ["VARIABLE RESPUESTA", "Precio publicado en USD. Se modela en escala logarítmica."],
   ["INFORMACIÓN DISPONIBLE", "Superficie, ambientes, amenities, ubicación (coordenadas, comuna, distancia a subte y parques, delitos) y tipo de unidad. Todo se conoce al publicar."]].forEach(([h, t], i) => {
    const y = 1.8 + i * 1.7, hh = i === 2 ? 1.85 : 1.5;
    card(s, 7.2, i === 2 ? 1.8 + 3.4 : y, 5.5, i === 2 ? 1.65 : 1.5);
    kicker(s, h, 7.5, (i === 2 ? 5.2 : y) + 0.2, 5);
    txt(s, t, { x: 7.5, y: (i === 2 ? 5.2 : y) + 0.55, w: 4.95, h: i === 2 ? 1.0 : 0.85, fontSize: 14 });
  });

  // 3 · Producción
  s = slide("Cómo funcionaría en producción",
    "(1:00) Cuatro pasos: el analista carga el inmueble, el modelo lo tasa, y se marca como candidata solo si la brecha con el precio publicado supera el margen de error del modelo (~20%, donde caen 2 de cada 3 predicciones). Insisto en que el modelo prioriza, no decide: la decisión de compra la toma el equipo con inspección y negociación. El reentrenamiento es simple porque los scrapers y los scripts ya existen.");
  const steps = [["1", "Input", "El analista carga los datos del inmueble: superficie, ambientes, amenities y dirección."], ["2", "Modelo", "Promedio de XGBoost y LightGBM: devuelve el precio esperado en USD."], ["3", "Output", "Precio esperado y brecha vs. publicado. Se marca solo si supera ~20 %, el margen del modelo."], ["4", "Reentrenamiento", "Se vuelve a scrapear y a correr train_model.py; el modelo se reemplaza."]];
  steps.forEach(([n, h, t], i) => {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.8, 2.85, 2.55);
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: 2.0, w: 0.5, h: 0.5, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
    txt(s, n, { x: x + 0.25, y: 2.0, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, h, { x: x + 0.25, y: 2.65, w: 2.4, h: 0.4, fontFace: HEAD, fontSize: 18, bold: true, color: NAVY });
    txt(s, t, { x: x + 0.25, y: 3.1, w: 2.4, h: 1.2, fontSize: 14, color: GREY });
    if (i < 3) txt(s, "›", { x: x + 2.85, y: 2.75, w: 0.25, h: 0.5, fontSize: 24, color: GREY, align: "center", valign: "middle" });
  });
  kicker(s, "VENTAJAS FRENTE A COMPARAR A OJO", 0.6, 4.75, 8);
  [["Criterio replicable", "El mismo modelo para todas las propiedades."], ["Escala", "Cientos de publicaciones en segundos."], ["Foco", "El analista revisa solo las candidatas."], ["Transparencia", "Se ve qué variables empujan cada precio."]].forEach(([h, t], i) => {
    const x = 0.6 + i * 3.1;
    txt(s, h, { x, y: 5.15, w: 2.85, h: 0.35, fontSize: 16, bold: true, color: NAVY });
    txt(s, t, { x, y: 5.55, w: 2.85, h: 0.7, fontSize: 14, color: GREY });
  });
  card(s, 0.6, 6.3, 12.1, 0.6, "FFF1E8");
  txt(s, "El modelo no decide la compra: prioriza qué mirar primero.", { x: 0.85, y: 6.3, w: 11.6, h: 0.6, fontSize: 15, bold: true, color: ORANGE, valign: "middle" });

  // 4 · Dataset
  s = slide("3.868 publicaciones, 3.510 listas para modelar",
    "(1:30) El dataset sale de un pipeline propio: scraping de Argenprop y Remax, geocodificado con el callejero oficial y enriquecido con delitos, subte, parques y Censo 2022. Saqué los duplicados entre portales y las superficies absurdas, y excluí el 1% más caro (p99). Dejé 20% como test, agrupado por propiedad. Las limitaciones importan: es precio publicado, un solo corte en el tiempo, y alrededor de 10% sin geocodificar.");
  [[num(3868), "publicaciones de venta", "Argenprop 1.936 · Remax 1.932 · 91 columnas con features"], [num(3551), "sin duplicados entre portales", "se descartan 317 publicaciones repetidas"], [num(3510), "tras filtros de calidad", "superficie > 10 m² y precio hasta el percentil 99"], ["2.805 / 705", "train / test (80 / 20)", "partición agrupada por propiedad"]].forEach(([n, l, d], i) => {
    const y = 1.75 + i * 1.28;
    card(s, 0.6, y, 6.7, 1.12);
    txt(s, n, { x: 0.85, y, w: 2.5, h: 1.12, fontFace: HEAD, fontSize: i === 3 ? 24 : 30, bold: true, color: i === 3 ? ORANGE : NAVY, valign: "middle" });
    txt(s, l, { x: 3.4, y: y + 0.16, w: 3.7, h: 0.4, fontSize: 16, bold: true });
    txt(s, d, { x: 3.4, y: y + 0.56, w: 3.7, h: 0.5, fontSize: 12, color: GREY });
  });
  kicker(s, "LÍMITES DE LA INFORMACIÓN", 7.8, 1.8, 5);
  [["Precio publicado, no de cierre", "El cierre es ~4,9 % menor en promedio."], ["Un solo corte en el tiempo (2026)", "Sin historia ni estacionalidad."], ["~10 % sin geocodificar", "Sin comuna ni distancias; el modelo los tolera."], ["Sin estado de conservación", "Calidad de terminaciones y piso no están."]].forEach(([h, t], i) => {
    const y = 2.25 + i * 1.12;
    txt(s, h, { x: 7.8, y, w: 4.9, h: 0.35, fontSize: 16, bold: true, color: NAVY });
    txt(s, t, { x: 7.8, y: y + 0.38, w: 4.9, h: 0.6, fontSize: 14, color: GREY });
  });

  // 5 · EDA precio
  s = slide("El precio tiene cola larga: modelamos en escala log",
    "(1:00) La media (164 mil) está muy por encima de la mediana (130 mil): pocas propiedades muy caras. En escala log la distribución es casi simétrica, y además un error porcentual es lo natural para precios. Por eso el target es log(precio).");
  await img(s, "f1_distribucion_precio.png", 0.6, 1.8, 8.4, 4.6, "Histogramas del precio en escala original y logarítmica");
  [[`${num(Math.round(M.mediana_precio_train / 1000))} mil`, "USD · mediana del precio"], [`${num(Math.round(M.media_precio_train / 1000))} mil`, "USD · media del precio"]].forEach(([n, l], i) => {
    const y = 1.9 + i * 1.5;
    txt(s, n, { x: 9.5, y, w: 3.3, h: 0.8, fontFace: HEAD, fontSize: 38, bold: true, color: i === 0 ? BLUE : ORANGE, valign: "middle" });
    txt(s, l, { x: 9.5, y: y + 0.8, w: 3.3, h: 0.4, fontSize: 14, color: GREY });
  });
  txt(s, "Pocas propiedades muy caras tiran la media hacia arriba. Se predice log(precio) y se excluye el 1 % superior del entrenamiento.", { x: 9.5, y: 5.0, w: 3.3, h: 1.6, fontSize: 14 });

  // 6 · EDA comuna
  s = slide("La ubicación mueve el m²: de 1.077 a 3.022 USD",
    "(1:00) Mediana de USD por metro cuadrado cubierto por comuna. La 14 (Palermo) casi triplica a la 8. Ojo con las comunas 4 y 8: tienen pocas publicaciones, así que el modelo tiene menos información ahí.");
  await img(s, "f2_precio_m2_comuna.png", 0.6, 1.65, 7.3, 5.2, "Mediana de USD por m2 por comuna");
  txt(s, [{ text: "Casi 3 veces", options: { bold: true, fontSize: 26, color: BLUE, fontFace: HEAD, breakLine: true } }, { text: "entre la comuna más cara (14) y la más barata (8)", options: { fontSize: 14, color: GREY } }], { x: 8.4, y: 1.9, w: 4.3, h: 1.4 });
  txt(s, "La ubicación no es una sola variable: son coordenadas, comuna, distancia a subte y parques, delitos y liquidez de oferta. El modelo las combina.", { x: 8.4, y: 3.7, w: 4.3, h: 1.6, fontSize: 15 });
  txt(s, "Las comunas 4 y 8 tienen pocas publicaciones (n = 59 y 25): ahí hay menos evidencia.", { x: 8.4, y: 5.5, w: 4.3, h: 1.0, fontSize: 14, color: GREY });

  // 7 · EDA superficie
  s = slide("La superficie ordena el precio, con mucha dispersión",
    "(0:50) Correlación log-log de 0,79: la superficie es la variable más fuerte, pero a igual superficie el precio varía mucho. Esa dispersión es lo que explican la ubicación y los amenities. Las superficies de 10 m² o menos se filtran por posibles errores de carga.");
  await img(s, "f3_superficie_vs_precio.png", 0.6, 1.65, 7.0, 5.2, "Dispersión de superficie y precio en escala log");
  txt(s, "0,79", { x: 8.2, y: 1.9, w: 4.5, h: 0.9, fontFace: HEAD, fontSize: 44, bold: true, color: BLUE });
  txt(s, "correlación entre log(superficie) y log(precio)", { x: 8.2, y: 2.8, w: 4.5, h: 0.6, fontSize: 14, color: GREY });
  txt(s, "A igual superficie, el precio varía varias veces: ahí entran la ubicación y los amenities.", { x: 8.2, y: 3.8, w: 4.5, h: 1.1, fontSize: 15 });
  txt(s, "Se filtran superficies de 10 m² o menos (posibles errores de carga).", { x: 8.2, y: 5.2, w: 4.5, h: 0.9, fontSize: 14, color: GREY });

  // 8 · Evaluación
  s = slide("Cómo medimos: error porcentual y partición agrupada",
    "(1:15) Métrica principal: MAPE, porque un error de 30 mil USD pesa muy distinto en una propiedad de 60 mil que en una de 300 mil. Reporto MAE y R² sobre log como complementarias. La partición es agrupada por dirección y superficie: una misma propiedad publicada en dos portales nunca cae a ambos lados. El test se toca una sola vez.");
  kicker(s, "MÉTRICAS", 0.6, 1.8, 4);
  [["MAPE", "Error porcentual medio. Se entiende en negocio y no depende del nivel de precios."], ["MAE en USD", "Cuántos dólares se equivoca en promedio."], ["R² sobre log(precio)", "Qué parte de la variación explica el modelo."]].forEach(([h, t], i) => {
    const y = 2.2 + i * 1.35;
    card(s, 0.6, y, 5.3, 1.2);
    txt(s, h, { x: 0.85, y: y + 0.15, w: 4.8, h: 0.35, fontSize: 16, bold: true, color: i === 0 ? ORANGE : NAVY });
    txt(s, t, { x: 0.85, y: y + 0.52, w: 4.8, h: 0.62, fontSize: 13, color: GREY });
  });
  kicker(s, "PARTICIÓN", 6.6, 1.8, 4);
  s.addShape(pres.shapes.RECTANGLE, { x: 6.6, y: 2.3, w: 4.8, h: 0.8, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
  s.addShape(pres.shapes.RECTANGLE, { x: 11.4, y: 2.3, w: 1.3, h: 0.8, fill: { color: ORANGE }, line: { color: ORANGE, width: 0 } });
  txt(s, "Train · 2.805", { x: 6.6, y: 2.3, w: 4.8, h: 0.8, fontSize: 18, bold: true, color: WHITE, align: "center", valign: "middle" });
  txt(s, "Test · 705", { x: 11.4, y: 2.3, w: 1.3, h: 0.8, fontSize: 14, bold: true, color: WHITE, align: "center", valign: "middle" });
  txt(s, "CV agrupada de 5 folds: para elegir modelo e hiperparámetros.", { x: 6.6, y: 3.25, w: 4.7, h: 0.8, fontSize: 14 });
  txt(s, "Se usa una sola vez, para la métrica final.", { x: 11.4, y: 3.25, w: 1.35, h: 1.4, fontSize: 12, color: GREY });
  txt(s, [{ text: "Agrupada por propiedad", options: { bold: true, breakLine: true } }, { text: "Una misma propiedad publicada en dos portales nunca queda en train y test a la vez.", options: { color: GREY } }], { x: 6.6, y: 4.5, w: 6.1, h: 1.2, fontSize: 15 });
  txt(s, [{ text: "Robustez", options: { bold: true, breakLine: true } }, { text: "Agrupando por comuna (zona nunca vista) el MAPE sube de 18,6 % a 23,6 %.", options: { color: GREY } }], { x: 6.6, y: 5.75, w: 6.1, h: 1.0, fontSize: 15 });

  // 9 · Modelos
  s = slide("Probamos varios modelos: ganan los boosting",
    "(1:30) Probé 8 modelos con la misma validación cruzada; acá muestro los principales y la tabla completa está en el Anexo A. Baseline: mediana de USD por m² por comuna y tipología, que ya da 27,3% de error en CV. Los modelos de boosting (XGBoost, CatBoost y LightGBM) bajan a 18,5 o 19. La búsqueda aleatoria de hiperparámetros, 30 iteraciones por modelo, no mejoró nada: el techo está en los datos y las features, no en el tuning. Las diferencias entre los mejores son de décimas; elegí XGBoost más LightGBM por simplicidad, porque comparten matriz de features y se entregan fácil.");
  card(s, 0.9, 2.0, 4.9, 3.2);
  kicker(s, "BASELINE", 1.3, 2.3, 4);
  txt(s, "27,3 %", { x: 1.3, y: 2.9, w: 4.1, h: 1.2, fontFace: HEAD, fontSize: 60, bold: true, color: NAVY });
  txt(s, "regla simple: mediana de USD/m² por comuna y tipología", { x: 1.3, y: 4.3, w: 4.1, h: 0.7, fontSize: 15, color: GREY });
  txt(s, "›", { x: 5.9, y: 3.1, w: 1.5, h: 1.0, fontSize: 54, color: GREY, align: "center", valign: "middle" });
  card(s, 7.5, 2.0, 4.9, 3.2, "FFF1E8");
  kicker(s, "MEJORES MODELOS (BOOSTING)", 7.9, 2.3, 4.4);
  txt(s, "18,5 %", { x: 7.9, y: 2.9, w: 4.1, h: 1.2, fontFace: HEAD, fontSize: 60, bold: true, color: ORANGE });
  txt(s, "XGBoost y CatBoost (LightGBM, 18,8 %); el tuning no los mejoró", { x: 7.9, y: 4.3, w: 4.1, h: 0.7, fontSize: 15, color: GREY });
  txt(s, "Error porcentual medio (MAPE) en validación cruzada de 5 folds. Otros modelos probados: Anexo A.", { x: 0.9, y: 5.7, w: 11.5, h: 0.5, fontSize: 13, color: GREY });

  // 10 · Modelo final
  s = slide("Modelo final: XGBoost + LightGBM promediados",
    "(1:30) El modelo final promedia las predicciones de log-precio de XGBoost y LightGBM, con 51 variables, entrenado sobre 2.805 propiedades. En test, 705 propiedades que nunca vio: MAPE 17,5%, contra 25,2% del baseline; el MAE baja de casi 42 mil a 31 mil dólares. Dos de cada tres predicciones caen dentro de más/menos 20% del precio real. El resultado en test es consistente con la CV (18,6%), lo que indica que no hay sobreajuste.");
  await img(s, "f5_predicho_vs_real.png", 0.6, 1.65, 5.6, 5.2, "Precio predicho contra precio real en test");
  const hdr = (t) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: NAVY }, fontSize: 13, align: "center", valign: "middle" } });
  const cell = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 14, align: "center", valign: "middle", color: INK }, o) });
  s.addTable([[hdr("Test (705)"), hdr("Baseline"), hdr("Modelo final")],
    [cell("MAPE", { bold: true, align: "left" }), cell("25,2 %"), cell("17,5 %", { bold: true, color: ORANGE })],
    [cell("MAE (USD)", { bold: true, align: "left" }), cell("41.915"), cell("31.095", { bold: true, color: ORANGE })],
    [cell("R² (log)", { bold: true, align: "left" }), cell("0,755"), cell("0,874", { bold: true, color: ORANGE })]],
    { x: 6.7, y: 1.8, w: 6.0, colW: [2.0, 2.0, 2.0], rowH: 0.5, border: { type: "solid", color: LINE, pt: 1 }, fontFace: BODY });
  txt(s, "67,5 %", { x: 6.7, y: 4.1, w: 2.6, h: 0.8, fontFace: HEAD, fontSize: 40, bold: true, color: BLUE, valign: "middle" });
  txt(s, "de las predicciones caen dentro de ±20 % del precio real", { x: 9.4, y: 4.1, w: 3.3, h: 0.8, fontSize: 14, color: GREY, valign: "middle" });
  txt(s, "13,3 %", { x: 6.7, y: 5.1, w: 2.6, h: 0.8, fontFace: HEAD, fontSize: 40, bold: true, color: BLUE, valign: "middle" });
  txt(s, "error porcentual mediano: la mitad de las propiedades erra menos que esto", { x: 9.4, y: 5.1, w: 3.3, h: 0.8, fontSize: 14, color: GREY, valign: "middle" });
  txt(s, "Árboles de gradiente sobre log(precio), 51 variables, 2.805 propiedades de entrenamiento. En CV, 18,6 %: consistente con el test.", { x: 6.7, y: 6.1, w: 6.0, h: 0.75, fontSize: 13, color: GREY });

  // 11 · Importancia
  s = slide("Qué mueve el precio: tamaño y ubicación",
    "(1:15) Contribución media absoluta de cada variable al log-precio, calculada con las contribuciones de los árboles sobre el test. El tamaño explica casi la mitad; ubicación y entorno un cuarto. Para ver cuánto aporta la ubicación saqué todas sus variables y reentrené: el MAPE sube de 18,6 a 24,6 por ciento. Los amenities suman mucho porque son muchas variables chicas. La fuente de publicación aporta 5%: refleja diferencias de perfil entre portales, no valor del inmueble.");
  await img(s, "f6_importancia.png", 0.6, 1.6, 12.1, 4.2, "Importancia por grupo de variables y por variable individual");
  [["46 %", "Tamaño y ambientes: la superficie es la variable más fuerte."], ["24 %", "Ubicación y entorno. Sin ellas, el MAPE sube de 18,6 % a 24,6 %."], ["22 %", "Amenities: muchas variables chicas que suman (balcón, pileta, cochera…)."]].forEach(([n, t], i) => {
    const x = 0.6 + i * 4.1;
    txt(s, n, { x, y: 5.85, w: 1.3, h: 0.9, fontFace: HEAD, fontSize: 30, bold: true, color: i === 1 ? ORANGE : BLUE, valign: "middle" });
    txt(s, t, { x: x + 1.3, y: 5.85, w: 2.6, h: 0.9, fontSize: 13, color: GREY, valign: "middle" });
  });

  // 12 · Limitaciones y mejoras
  s = slide("Limitaciones y qué mejoraríamos",
    "(1:15) Dónde falla: en las propiedades más caras el error mediano es 17%, contra 12 a 14% en el resto, porque hay menos ejemplos y más heterogeneidad. Con más tiempo o recursos: precio de cierre en lugar del publicado, más datos y repetidos en el tiempo, features que hoy no tengo como estado de conservación, fotos y texto, e intervalos de predicción para saber cuándo desconfiar. Y una capa de perfil de inversor, con reglas de presupuesto, zona y riesgo sobre la tasación; hoy no tenemos datos de inversores ni de retorno, por eso el modelo no recomienda comprar.");
  await img(s, "f7_error_segmento.png", 0.6, 1.7, 6.2, 2.7, "Error porcentual mediano por cuartil de precio y tipología");
  txt(s, [{ text: "Dónde falla. ", options: { bold: true } }, { text: "En las propiedades más caras el error mediano llega a 17,3 %, contra 12–14 % en el resto: hay menos ejemplos y más heterogeneidad." }], { x: 0.6, y: 4.7, w: 6.2, h: 1.2, fontSize: 15 });
  txt(s, "Con 3.510 propiedades y un solo corte, el techo del modelo lo marcan los datos más que el algoritmo.", { x: 0.6, y: 6.0, w: 6.2, h: 0.8, fontSize: 14, color: GREY });
  kicker(s, "CON MÁS TIEMPO O RECURSOS", 7.3, 1.8, 5);
  [["Precio de cierre", "en vez del precio publicado."], ["Más datos en el tiempo", "otros portales y relevamientos periódicos; validar por fecha."], ["Features nuevas", "estado de conservación, piso, fotos y texto de la descripción."], ["Intervalos de predicción", "para saber en qué publicaciones no confiar."], ["Perfil de inversor", "reglas (presupuesto, zona, riesgo) sobre la tasación; no es parte del modelo."]].forEach(([h, t], i) => {
    const y = 2.25 + i * 0.95;
    s.addShape(pres.shapes.OVAL, { x: 7.3, y: y + 0.05, w: 0.45, h: 0.45, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
    txt(s, String(i + 1), { x: 7.3, y: y + 0.05, w: 0.45, h: 0.45, fontSize: 14, bold: true, color: WHITE, align: "center", valign: "middle" });
    txt(s, h, { x: 8.0, y, w: 4.7, h: 0.35, fontSize: 16, bold: true, color: NAVY });
    txt(s, t, { x: 8.0, y: y + 0.38, w: 4.7, h: 0.65, fontSize: 14, color: GREY });
  });

  // 13 · Conclusiones
  s = pres.addSlide({ masterName: "OSCURO" });
  s.addNotes("(1:00) Cierre: tres mensajes. Uno, el modelo reduce el error de 25 a 17,5% respecto de una regla simple. Dos, tamaño y ubicación explican casi todo. Tres, para mejorar hace falta mejor información más que un algoritmo más complejo. Y siempre: el modelo prioriza, no decide. Muchas gracias.");
  txt(s, "Conclusiones", { x: 0.8, y: 0.6, w: 11, h: 0.9, fontFace: HEAD, fontSize: 36, bold: true, color: WHITE });
  [["Caso de negocio claro", "Un modelo de valuación que prioriza qué propiedades revisar; no decide la compra."],
   ["Mejor que una regla simple", "MAPE de 17,5 % contra 25,2 % del baseline en test; 2 de cada 3 predicciones a ±20 %."],
   ["Tamaño y ubicación", "Explican ~70 % de la contribución; sin ubicación, el error sube de 18,6 % a 24,6 %."],
   ["El techo son los datos", "El tuning no mejoró nada: más datos y mejores features valen más que otro algoritmo."],
   ["Honestidad sobre los límites", "Precio publicado, un solo corte en el tiempo y menor precisión en propiedades caras."],
   ["Reproducible", "Dos scripts: uno entrena y guarda el modelo, otro lo aplica al test (mismas predicciones al repetir)."]].forEach(([h, t], i) => {
    const x = 0.8 + (i % 2) * 6.0, y = 1.75 + Math.floor(i / 2) * 1.75;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.7, h: 1.55, fill: { color: "17395E" }, line: { color: "17395E", width: 0 }, rectRadius: 0.08 });
    txt(s, h, { x: x + 0.3, y: y + 0.2, w: 5.1, h: 0.4, fontSize: 17, bold: true, color: ORANGE });
    txt(s, t, { x: x + 0.3, y: y + 0.65, w: 5.1, h: 0.8, fontSize: 14, color: WHITE });
  });

  // Anexo
  s = slide("Anexo A · Resultados completos de la selección", "Tabla completa de CV agrupada (5 folds) sobre train.");
  const rows = fs.readFileSync(path.join(__dirname, "..", "resultados_seleccion.csv"), "utf8").trim().split("\n").slice(1).map((l) => l.split(","));
  const nm = (n) => n.replace("Baseline: mediana USD/m2 por comuna x tipologia", "Baseline (mediana USD/m² comuna × tipología)").replace(/^Ensamble promedio .*/, "Ensamble CatBoost + XGBoost + LightGBM").replace(" (Barrio/Comuna cat.)", " (Barrio/Comuna categóricas)");
  const f = (v, d) => Number(v).toFixed(d).replace(".", ",");
  const body = rows.map((r) => [cell(nm(r[0]), { align: "left" }), cell(f(r[1], 3)), cell(f(r[2] * 100, 1) + " %"), cell(Math.round(r[3]).toLocaleString("es-AR")), cell(f(r[4] * 100, 1) + " %")]);
  s.addTable([[hdr("Modelo"), hdr("R² (log)"), hdr("MAPE"), hdr("MAE (USD)"), hdr("Error mediano")], ...body], { x: 0.6, y: 1.7, w: 12.1, colW: [5.3, 1.7, 1.7, 1.7, 1.7], rowH: 0.45, border: { type: "solid", color: LINE, pt: 1 }, fontFace: BODY });
  txt(s, "Final: promedio XGBoost + LightGBM con hiperparámetros de búsqueda aleatoria (CV 18,6 %, test 17,5 %).", { x: 0.6, y: 6.5, w: 12.1, h: 0.4, fontSize: 13, color: GREY });

  s = slide("Anexo B · Variables del modelo", "51 columnas tras codificar categóricas.");
  [["Tamaño y ambientes", "Superficie cubierta y total, log superficie, % superficie descubierta, ambientes, dormitorios, baños."], ["Ubicación y entorno", "Latitud, longitud, comuna, distancia a subte y a parques, tasa de delitos de la comuna, liquidez de oferta de la comuna."], ["Amenities", "17 indicadores (balcón, terraza, cochera, pileta, SUM, gimnasio, seguridad 24 hs…) e índice de amenities."], ["Tipo y estado", "A estrenar, tipología (monoambiente a 4+), disposición y tipo de unidad."], ["Fuente", "Portal de publicación (Argenprop o Remax)."]].forEach(([h, t], i) => {
    const y = 1.7 + i * 0.9;
    card(s, 0.6, y, 12.1, 0.78);
    txt(s, h, { x: 0.85, y, w: 3.0, h: 0.78, fontSize: 16, bold: true, color: NAVY, valign: "middle" });
    txt(s, t, { x: 4.0, y, w: 8.5, h: 0.78, fontSize: 14, color: GREY, valign: "middle" });
  });
  txt(s, "Excluidas a propósito: antigüedad (bug de origen en el dataset), rentabilidad y payback (derivadas de la renta imputada), precio por m² (contiene el target).", { x: 0.6, y: 6.4, w: 12.1, h: 0.45, fontSize: 12, color: GREY });

  s = slide("Anexo C · Ablación y robustez", "CV agrupada de 5 folds sobre train con XGBoost y los hiperparámetros finales.");
  s.addTable([[hdr("Escenario"), hdr("R² (log)"), hdr("MAPE")], [cell("Todas las variables", { align: "left" }), cell("0,859"), cell("18,6 %", { bold: true, color: ORANGE })], [cell("Sin ubicación y entorno", { align: "left" }), cell("0,776"), cell("24,6 %")], [cell("Agrupando por comuna (zona nunca vista)", { align: "left" }), cell("0,799"), cell("23,6 %")]],
    { x: 0.6, y: 1.8, w: 12.1, colW: [7.1, 2.5, 2.5], rowH: 0.6, border: { type: "solid", color: LINE, pt: 1 }, fontFace: BODY });
  txt(s, "La ubicación aporta ~6 puntos de MAPE. Con una comuna nunca vista el modelo pierde ~5 puntos: generaliza razonablemente, pero depende de tener publicaciones de cada zona.", { x: 0.6, y: 4.6, w: 12.1, h: 1.2, fontSize: 16 });

  s = slide("Anexo D · Cómo reproducir", "Repositorio y comandos.");
  txt(s, "github.com/kiaranatale/Analitica-Predictiva  ·  carpeta examen-final/", { x: 0.6, y: 1.8, w: 12.1, h: 0.4, fontSize: 16, bold: true, color: NAVY });
  card(s, 0.6, 2.4, 12.1, 2.7, "0E2A47");
  txt(s, "pip install -r requirements.txt\npython make_split.py     # train.csv / test.csv agrupados por propiedad\npython train_model.py    # entrena y guarda models/final_model.joblib\npython predict.py        # aplica el modelo al test y muestra las métricas", { x: 0.9, y: 2.6, w: 11.5, h: 2.3, fontFace: "Courier New", fontSize: 15, color: WHITE, valign: "middle" });
  txt(s, "Repetir el entrenamiento da predicciones idénticas (semillas fijas). select_models.py, tune.py, ablacion_ubicacion.py y make_figures.py documentan la selección y las figuras.", { x: 0.6, y: 5.4, w: 12.1, h: 1.0, fontSize: 15, color: GREY });

  await pres.writeFile({ fileName: path.join(__dirname, "Presentacion_Examen_Final.pptx") });
  console.log("ok");
})();
