// Génère docs/Presentation_prevision_prix_electricite.pptx (10 slides, 16:9 large)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");   // npm install pptxgenjs, puis : node src/analysis/build_presentation.js
const FIG = path.join(ROOT, "figures", "slides");
const OUTF = path.join(ROOT, "docs", "Presentation_prevision_prix_electricite.pptx");

const NAVY = "0E1E36", NAVY2 = "1B3254", AMBER = "F2A900", AMBERD = "9A6B00", AMBERL = "FDF3D6";
const INK = "1E2A3B", MUTED = "5B6677", LIGHT = "F4F6F9", ICE = "C9D6EA";
const GREY = "B4BCC8", WHITE = "FFFFFF";
const FONT = "Calibri";

function pngSize(f) {
  const b = fs.readFileSync(f);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function img(slide, name, x, y, { w, h }) {
  const f = path.join(FIG, name);
  const s = pngSize(f);
  if (w && !h) h = (w * s.h) / s.w;
  if (h && !w) w = (h * s.w) / s.h;
  slide.addImage({ path: f, x, y, w, h, altText: name });
  return { w, h };
}
// hauteur estimée d'un texte (pouces) : largeur moyenne d'un caractère Calibri ≈ 0,42 em
function textH(text, w, size) {
  const perLine = Math.floor((w * 72) / (size * 0.42));
  const lines = text.split("\n").reduce((n, p) => n + Math.max(1, Math.ceil(p.length / perLine)), 0);
  return (lines * size * 1.2) / 72;
}

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "Prévision du prix day-ahead de l'électricité";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  objects: [
    { text: { text: "Prévision du prix day-ahead de l'électricité · Allemagne et France",
      options: { x: 0.6, y: 7.08, w: 9, h: 0.3, fontFace: FONT, fontSize: 10, color: "8A94A3", margin: 0 } } },
  ],
  slideNumber: { x: 12.25, y: 7.08, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 10, color: "8A94A3", align: "right" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: NAVY }, objects: [] });

// motif : pastille ambre numérotée devant chaque titre
function header(slide, num, title) {
  slide.addShape(pres.shapes.OVAL, { x: 0.6, y: 0.42, w: 0.62, h: 0.62, fill: { color: AMBER }, line: { color: AMBER } });
  slide.addText(num, { x: 0.6, y: 0.42, w: 0.62, h: 0.62, align: "center", valign: "middle", fontFace: FONT,
    fontSize: 16, bold: true, color: NAVY, margin: 0, isTextBox: true });
  slide.addText(title, { x: 1.4, y: 0.33, w: 11.4, h: 0.8, fontFace: FONT, fontSize: 27, bold: true, color: NAVY,
    valign: "middle", margin: 0, isTextBox: true });
}
const NBSP = " ";
const nb = t => t.replace(/ ([:?!%€»])/g, NBSP + "$1").replace(/« /g, "«" + NBSP).replace(/(\d) (\d{3})/g, "$1" + NBSP + "$2");
function fixRuns(r) { return typeof r === "string" ? nb(r) : r.map(x => Object.assign({}, x, { text: nb(x.text) })); }
function para(slide, runs, opt) {
  slide.addText(fixRuns(runs), Object.assign({ fontFace: FONT, color: INK, valign: "top", margin: 0, isTextBox: true }, opt));
}
// puces : chaque item est une phrase, ou [début en gras, suite] ; jamais de point final
function bullets(items, size = 14, after = 7, color = INK) {
  return items.flatMap((it, i) => {
    const last = i === items.length - 1;
    const [b, t0] = Array.isArray(it) ? it : ["", it];
    const t = t0.replace(/\.\s*$/, "").replace(/^\s+/, "");
    const base = { color, fontSize: size, paraSpaceAfter: after };
    if (!b) return [{ text: t, options: Object.assign({}, base, { bullet: { indent: 14 }, breakLine: !last }) }];
    const sep = /^[,.]/.test(t) ? "" : " ";
    return [
      { text: b + sep, options: Object.assign({}, base, { bold: true, bullet: { indent: 14 } }) },
      { text: t, options: Object.assign({}, base, { breakLine: !last }) },
    ];
  });
}
function card(slide, x, y, w, h, fill = LIGHT) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
}
// carte titre + texte, hauteur calculée ; renvoie la hauteur utilisée
function textCard(slide, x, y, w, title, body, { fill = LIGHT, size = 12, titleColor = NAVY, bodyColor = INK, minH = 0 } = {}) {
  const iw = w - 0.36;
  const h = Math.max(minH, 0.12 + (size + 1.5) * 1.25 / 72 + textH(body, iw, size) + 0.1);
  card(slide, x, y, w, h, fill);
  para(slide, [{ text: title, options: { bold: true, color: titleColor, fontSize: size + 1.5, breakLine: true } },
    { text: body, options: { color: bodyColor } }], { x: x + 0.18, y: y + 0.1, w: iw, h: h - 0.15, fontSize: size });
  return h;
}
function stat(slide, x, y, w, big, small, { color = NAVY, fill = LIGHT, h = 1.18, bigSize = 26, smallColor = MUTED, smallSize = 12 } = {}) {
  card(slide, x, y, w, h, fill);
  para(slide, big, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.5, fontSize: bigSize, bold: true, color });
  para(slide, small, { x: x + 0.2, y: y + 0.62, w: w - 0.4, h: h - 0.68, fontSize: smallSize, color: smallColor });
}
function arrow(slide, x, y) {
  slide.addShape(pres.shapes.RIGHT_ARROW, { x, y, w: 0.28, h: 0.36, fill: { color: AMBER }, line: { color: AMBER } });
}

// ---------- 1. Titre / introduction ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  para(s, "AI in Finance · Projet de Machine Learning", { x: 0.7, y: 0.6, w: 8, h: 0.4, fontSize: 14, bold: true, color: AMBER });
  para(s, "Prévoir les 24 prix de l'électricité du lendemain", { x: 0.7, y: 1.15, w: 8.2, h: 1.9, fontSize: 42, bold: true, color: WHITE });
  para(s, "Quelles données et quels modèles améliorent la prévision day-ahead en Allemagne et en France (2018-2026) ?",
    { x: 0.7, y: 3.15, w: 8.0, h: 0.85, fontSize: 19, color: ICE });
  para(s, [
    { text: "Le problème. ", options: { bold: true, color: AMBER } },
    { text: "Chaque jour avant 12h, une enchère européenne fixe les 24 prix horaires de l'électricité du lendemain. Producteurs, fournisseurs, industriels et exploitants de batteries s'en servent pour décider quand produire, stocker ou consommer. Mieux prévoir ce prix, c'est prendre de meilleures décisions.", options: { color: WHITE } },
  ], { x: 0.7, y: 4.25, w: 7.9, h: 1.5, fontSize: 15 });
  para(s, "[Membres du groupe : Prénom Nom · Prénom Nom · Prénom Nom · Prénom Nom]", { x: 0.7, y: 6.15, w: 8, h: 0.35, fontSize: 13, bold: true, color: WHITE });
  para(s, "Encadrants : N. de Roux et M. El Fakir · Décembre 2026", { x: 0.7, y: 6.55, w: 8, h: 0.35, fontSize: 12, color: ICE });
  const sx = 9.3, sw = 3.45;
  const o = { color: AMBER, fill: NAVY2, h: 1.6, bigSize: 32, smallColor: WHITE };
  stat(s, sx, 0.75, sw, "× 2", "Dans une même journée, l'heure la plus chère coûte en médiane deux fois plus que la moins chère.", o);
  stat(s, sx, 2.5, sw, "30 %", "des jours de 2025-2026 ont au moins une heure à prix négatif, contre 1 à 12 % en 2018-2019.", o);
  stat(s, sx, 4.25, sw, "−500 → 2 988", "€/MWh. Ce sont les prix extrêmes observés (Allemagne en 2026, France en 2022).", Object.assign({}, o, { bigSize: 28 }));
  para(s, "Cette volatilité rend la prévision difficile, mais elle donne de la valeur à qui sait l'anticiper.", { x: sx, y: 6.05, w: sw, h: 0.7, fontSize: 12, italic: true, color: ICE });
  s.addNotes("Introduction (environ 1 min). Chaque jour avant midi, l'électricité du lendemain est achetée et vendue heure par heure lors de l'enchère day-ahead européenne. Ce prix sert de référence à tout le système électrique. Les producteurs, les fournisseurs, les industriels et les exploitants de batteries décident à partir de lui quand produire, stocker ou consommer. Ce prix est très volatil. Dans une même journée, l'heure la plus chère vaut en médiane deux fois la moins chère. En 2025-2026, un jour sur trois a au moins une heure à prix négatif. Les extrêmes vont de -500 à près de 3 000 €/MWh. Notre question est la suivante : jusqu'où peut-on améliorer la prévision des 24 prix du lendemain en Allemagne et en France, et quelles données et quels modèles l'améliorent ? Nous partons d'un article de référence (Lago et al. 2021, Jędrzejewski et al. 2022), qui sert de point de départ et non d'objectif.");
}

// ---------- 2. Comment se forme le prix, ce que nous prévoyons ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "01", "Comment se forme le prix, et ce que nous prévoyons");
  para(s, "Le prix est fixé par la dernière centrale appelée (merit order)", { x: 0.6, y: 1.3, w: 6.4, h: 0.35, fontSize: 15, bold: true, color: NAVY });
  const d = img(s, "merit.png", 0.5, 1.7, { w: 6.45 });
  para(s, bullets([
    "Chaque heure, l'enchère appelle les centrales de la moins chère à la plus chère, jusqu'à couvrir la demande",
    "Toutes les centrales appelées sont payées au prix de la dernière, souvent une centrale à gaz",
    "Prévoir le prix revient donc à prévoir la demande, la production éolienne et solaire, et le coût de la centrale qui fixera le prix",
    "Avec le couplage européen, cette dernière centrale peut se trouver dans un pays voisin",
  ], 13, 5), { x: 0.6, y: 1.7 + d.h + 0.1, w: 6.35, h: 6.95 - (1.7 + d.h + 0.1) });

  const x = 7.35, w = 5.4;
  para(s, "Ce que nous prévoyons, et avec quelles données", { x, y: 1.3, w, h: 0.35, fontSize: 15, bold: true, color: NAVY });
  const rows = [
    ["La cible", "Chaque jour, nous prévoyons les 24 prix horaires du lendemain, en €/MWh, pour l'Allemagne et pour la France. C'est une régression à 24 sorties. Les prix peuvent être négatifs."],
    ["Le moment", "La prévision doit être prête avant l'enchère de 12h, la veille. Une donnée n'est utilisée que si elle est publiée avant cette heure."],
    ["L'historique", "Nous disposons de 2 952 jours, d'octobre 2018 à octobre 2026, soit 70 848 prix horaires par pays."],
    ["Les variables", "Le modèle de départ utilise 247 variables : les prix passés, les prévisions de consommation, d'éolien et de solaire, et le jour de la semaine. Nous avons testé 22 sources de plus."],
    ["Les sources", "ENTSO-E et energy-charts.info (Fraunhofer ISE), JAO, RTE, EEX, LCCC, regelleistung.net, GIE AGSI+, OpenHolidays et Yahoo Finance."],
  ];
  let y = 1.72;
  rows.forEach(([k, t], i) => {
    y += textCard(s, x, y, w, k, t, { size: 11.5, fill: i === 1 ? AMBERL : LIGHT }) + 0.09;
  });
  s.addNotes("Contexte et données (environ 1 min 15). Pour comprendre ce qu'on prévoit, il faut savoir comment se forme le prix. Chaque heure, l'enchère classe les centrales de la moins chère à la plus chère : d'abord l'éolien et le solaire, dont le coût de production est presque nul, puis le nucléaire et l'hydraulique, puis le lignite, le charbon et enfin le gaz. On appelle les centrales dans cet ordre jusqu'à couvrir la demande, et toutes sont payées au prix de la dernière appelée. Le schéma le montre : un midi ensoleillé, la demande est couverte avant le gaz et le prix est bas. Un soir d'hiver, il faut appeler le gaz et le prix monte. Prévoir le prix, c'est donc prévoir la demande, l'éolien et le solaire, et le coût de la centrale qui sera la dernière appelée. Comme les marchés européens sont couplés, cette centrale peut être chez un voisin. Notre cible : les 24 prix horaires du lendemain, en Allemagne et en France. La contrainte essentielle est le moment : la prévision doit être prête avant l'enchère de midi, donc on n'utilise que ce qui est publié avant. Nous avons 2 952 jours de données, 247 variables de départ, et nous avons testé 22 sources supplémentaires.");
}

// ---------- 3. Exploration ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "02", "Exploration : un prix volatil, qui change de régime");
  const d = img(s, "prix.png", 0.5, 1.3, { w: 8.45 });
  para(s, "Prix moyen journalier, d'octobre 2018 à octobre 2026. Les bandes ambre montrent l'année de validation puis les deux ans de test.",
    { x: 0.6, y: 1.3 + d.h + 0.02, w: 8.3, h: 0.3, fontSize: 11, italic: true, color: MUTED });
  const by3 = 1.3 + d.h + 0.42;
  para(s, bullets([
    ["La distribution est très asymétrique", ", de −500 à 2 988 €/MWh. Nous mesurons donc l'erreur par la MAE, moins sensible aux pics, et transformons le prix avant l'apprentissage"],
    ["Le marché a connu deux régimes.", "Pendant la crise de 2021-2023, le prix du gaz a été multiplié par dix. Depuis, le solaire fait chuter les prix de midi et multiplie les prix négatifs"],
    ["Le prix suit la demande résiduelle prévue", " (consommation moins éolien et solaire) et les prix des pays voisins, comme l'annonce le merit order"],
  ], 13, 5), { x: 0.6, y: by3, w: 8.3, h: 6.95 - by3 });
  const sx = 9.3, sw = 3.45;
  stat(s, sx, 1.3, sw, "0", "valeur manquante dans les séries horaires, après reconstruction de 11 jours français.", { h: 1.08 });
  stat(s, sx, 2.5, sw, "6,5 % / 7,8 %", "des heures de 2026 ont un prix négatif en Allemagne et en France, contre 1 à 3 % en 2019-2020.", { h: 1.3 });
  stat(s, sx, 3.92, sw, "0,74 à 0,90", "C'est la corrélation entre le prix et la demande résiduelle prévue en Allemagne, selon l'année.", { h: 1.3 });
  stat(s, sx, 5.34, sw, "ADF et KPSS", "Les deux tests rejettent la racine unitaire et la stationnarité. Le prix change de régime, ce que le modèle traite sans différencier la série.", { h: 1.58, smallSize: 11.5 });
  s.addNotes("Exploration (environ 1 min). La série montre deux régimes. Pendant la crise de l'énergie de 2021-2023, le gaz a été multiplié par dix et les prix ont explosé. Depuis, le solaire fait chuter les prix en milieu de journée : en 2026, 6,5 % des heures en Allemagne et 7,8 % en France ont un prix négatif, contre 1 à 3 % avant. Les séries horaires n'ont aucune valeur manquante, après la reconstruction de 11 jours français. La distribution est très asymétrique, avec des pics extrêmes. C'est pourquoi nous mesurons l'erreur par la MAE, moins sensible aux pics que la RMSE, et pourquoi nous transformons le prix avant l'apprentissage. Le prix suit la demande résiduelle prévue, avec une corrélation de 0,74 à 0,90 en Allemagne, ce qui confirme le mécanisme du merit order. Enfin, les tests ADF et KPSS se contredisent : le prix n'est ni une marche aléatoire ni une série stationnaire. Son niveau et sa variance changent d'un régime à l'autre. Plutôt que de différencier la série, nous traitons ces changements dans le modèle, avec une transformation, un modèle par heure et des fenêtres glissantes.");
}

// ---------- 4. Variables et prétraitement ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "03", "Variables : chaque donnée entre à son heure de publication");
  const x0 = 0.6;
  para(s, "Ce qui est connu avant l'enchère de 12h (heure de Paris)", { x: x0, y: 1.3, w: 5.9, h: 0.35, fontSize: 15, bold: true, color: NAVY });
  const ev = [
    ["J-2", "Le prix de J-1 est fixé. Le modèle utilise les prix de J-1, J-2, J-3 et J-7, et les cours du gaz et du CO2"],
    ["8h30-9h30", "Les prix des réserves d'équilibrage du réseau sont publiés"],
    ["Matin", "Les prévisions de consommation, d'éolien et de solaire de J sont publiées, pour le pays et ses voisins"],
    ["10h30", "RTE publie la couleur Tempo et JAO publie les capacités d'échange (flow-based)"],
    ["Avant 11h", "Le prix britannique de J est connu"],
    ["11h-11h10", "Le résultat de l'enchère de CO2 et le prix suisse de J sont connus"],
    ["12h", "L'enchère européenne ferme et la prévision doit être prête"],
  ];
  const lw = 1.05, tx = x0 + lw + 0.35, tw = 6.35 - tx;
  let yy = 1.75;
  const ys = [];
  ev.forEach(([t, dsc], i) => {
    const h = Math.max(0.26, textH(dsc, tw, 12)) + 0.1;
    ys.push(yy);
    const last = i === ev.length - 1;
    para(s, t, { x: x0, y: yy, w: lw, h: 0.3, fontSize: 12, bold: true, color: last ? AMBERD : NAVY, align: "right" });
    para(s, dsc, { x: tx, y: yy, w: tw, h: h, fontSize: 12, bold: last, color: INK });
    yy += h;
  });
  s.addShape(pres.shapes.LINE, { x: x0 + lw + 0.17, y: ys[0] + 0.12, w: 0, h: ys[ys.length - 1] - ys[0], line: { color: GREY, width: 1.5 } });
  ys.forEach((v, i) => {
    const last = i === ys.length - 1;
    s.addShape(pres.shapes.OVAL, { x: x0 + lw + 0.1, y: v + 0.05, w: 0.15, h: 0.15, fill: { color: last ? AMBER : NAVY }, line: { color: last ? AMBER : NAVY } });
  });
  const by = yy + 0.15;
  para(s, bullets([
    "Chaque source est décalée à son heure de publication, pour que le modèle ne voie que ce qu'un opérateur connaît avant 12h",
    "Le prix et les variables sont centrés par la médiane, réduits par la MAD, puis transformés par arcsinh. Cela limite le poids des pics et accepte les prix négatifs",
    "Une valeur manquante est remplacée par la dernière valeur connue, et les données sont découpées dans l'ordre du temps",
  ], 12.5, 5), { x: x0, y: by, w: 5.75, h: 6.98 - by });

  const p = img(s, "profils.png", 6.65, 1.3, { w: 5.9 });
  para(s, "Le creux de midi, dû au solaire, s'est creusé. Chaque heure a sa dynamique, d'où un modèle par heure.",
    { x: 6.75, y: 1.3 + p.h + 0.02, w: 6.0, h: 0.3, fontSize: 11, italic: true, color: MUTED });
  const r = img(s, "residuelle.png", 6.65, 1.3 + p.h + 0.4, { h: 6.95 - (1.3 + p.h + 0.4) });
  const ry = 1.3 + p.h + 0.45, cx = 6.65 + r.w + 0.2, cw = 12.75 - cx;
  card(s, cx, ry, cw, 6.9 - ry, AMBERL);
  para(s, [
    { text: "Une relation non linéaire", options: { bold: true, color: NAVY, breakLine: true } },
    { text: "Le prix reste bas tant que le nucléaire et les renouvelables suffisent, puis monte fortement quand il faut appeler le gaz. C'est pourquoi nous testons des arbres et un réseau de neurones à côté du modèle linéaire.", options: { color: INK } },
  ], { x: cx + 0.15, y: ry + 0.12, w: cw - 0.3, h: 6.9 - ry - 0.2, fontSize: 12 });
  s.addNotes("Variables et prétraitement (environ 1 min). Les variables suivent le mécanisme du merit order. Les prévisions de consommation, d'éolien et de solaire disent quelle centrale sera la dernière appelée. Les prix passés et les cours du gaz et du CO2 disent combien elle coûte. La frise montre ce qui est connu le matin de la veille, heure par heure. Chaque source est décalée à son heure de publication : par exemple, le prix suisse n'est utilisé que parce qu'il est connu à 11h10, avant l'enchère de midi. Un script vérifie ces dates automatiquement. Le prix et les variables sont normalisés par la médiane et la MAD, puis transformés par arcsinh. C'est l'équivalent robuste d'un logarithme, qui accepte les prix négatifs. Les valeurs manquantes sont remplies par la dernière valeur connue, et le découpage respecte l'ordre du temps. Les deux graphiques justifient deux choix. Le profil horaire a beaucoup changé avec le solaire, donc nous traitons chaque heure à part. La relation avec la demande résiduelle est non linéaire, donc nous testons aussi des arbres et un réseau de neurones.");
}

// ---------- 5. Construction du modèle final ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "04", "Modélisation : comment le modèle final est construit");
  // frise chronologique
  const by = 1.3, bh = 0.46;
  const seg = [[0.6, 4.7, "E3E7ED", "Historique (10/2018 → 11/2023)", INK], [5.3, 2.75, "F8DE96", "Validation (11/2023 → 10/2024)", INK], [8.05, 4.7, AMBER, "Test (11/2024 → 10/2026)", NAVY]];
  seg.forEach(([x, w, c, t, tc]) => {
    s.addShape(pres.shapes.RECTANGLE, { x, y: by, w, h: bh, fill: { color: c }, line: { color: WHITE, width: 2 } });
    para(s, t, { x, y: by, w, h: bh, fontSize: 12.5, bold: true, color: tc, align: "center", valign: "middle" });
  });
  para(s, "Tous les choix sont faits sur l'année de validation, puis figés. Le test mesure ensuite l'erreur sur deux ans, sans revenir sur ces choix. Chaque jour, les modèles ne s'entraînent que sur les jours passés.",
    { x: 0.6, y: by + bh + 0.08, w: 12.15, h: 0.5, fontSize: 12.5, color: INK });

  const top = 2.5, bot = 6.2, H = bot - top;
  // 1. données
  const c1x = 0.6, c1w = 3.0;
  card(s, c1x, top, c1w, H);
  para(s, [{ text: "1. Choisir les données", options: { bold: true, color: NAVY, fontSize: 14, breakLine: true } },
    { text: "Chacune des 22 sources est ajoutée seule au modèle linéaire, sur la validation.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 5, breakLine: true } },
    { text: "Elle est gardée si l'erreur baisse d'au moins 0,5 %, ou si la baisse est significative (test de Diebold-Mariano, p < 0,10).", options: { breakLine: true } },
    { text: " ", options: { fontSize: 5, breakLine: true } },
    { text: "L'Allemagne garde 8 essais sur 23 et la France 13.", options: {} }],
    { x: c1x + 0.17, y: top + 0.12, w: c1w - 0.34, h: H - 0.2, fontSize: 12.5 });
  arrow(s, c1x + c1w + 0.06, top + H / 2 - 0.18);
  // 2. trois modèles
  const c2x = c1x + c1w + 0.4, c2w = 4.6;
  card(s, c2x, top, c2w, H);
  para(s, "2. Entraîner trois modèles différents", { x: c2x + 0.17, y: top + 0.12, w: c2w - 0.34, h: 0.3, fontSize: 14, bold: true, color: NAVY });
  const ms = [
    ["LEAR", "24 régressions LASSO, une par heure, qui choisissent elles-mêmes leurs variables. Elles sont estimées sur 4 fenêtres (de 8 semaines à 4 ans) et recalées chaque jour."],
    ["LightGBM", "1 500 petits arbres de décision, chacun corrigeant les erreurs des précédents. Il capte les effets de seuil et est réentraîné chaque semaine."],
    ["Réseau de neurones", "Un réseau à deux couches (256 et 128 neurones) qui prévoit les 24 heures d'un coup. Il est réentraîné chaque semaine."],
  ];
  let my = top + 0.52;
  const mh = (bot - 0.12 - my - 0.16) / 3;
  ms.forEach(([n, t]) => {
    card(s, c2x + 0.15, my, c2w - 0.3, mh, WHITE);
    para(s, [{ text: n + ". ", options: { bold: true, color: NAVY } }, { text: t, options: { color: INK } }],
      { x: c2x + 0.28, y: my + 0.08, w: c2w - 0.56, h: mh - 0.1, fontSize: 12 });
    my += mh + 0.08;
  });
  arrow(s, c2x + c2w + 0.06, top + H / 2 - 0.18);
  // 3. combinaison, puis la prévision
  const c3x = c2x + c2w + 0.4, c3w = 12.75 - c3x, ph = 0.95;
  card(s, c3x, top, c3w, H - ph - 0.1, AMBERL);
  para(s, [{ text: "3. Les combiner", options: { bold: true, color: NAVY, fontSize: 14, breakLine: true } },
    { text: "Pour chaque heure, chaque modèle reçoit un poids inversement proportionnel à son erreur des 7 derniers jours connus.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 5, breakLine: true } },
    { text: "Le modèle qui s'est le moins trompé récemment compte le plus.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 5, breakLine: true } },
    { text: "Les trois modèles ne se trompent pas les mêmes jours, donc leurs erreurs se compensent en partie.", options: {} }],
    { x: c3x + 0.17, y: top + 0.12, w: c3w - 0.34, h: H - ph - 0.3, fontSize: 12.5 });
  card(s, c3x, bot - ph, c3w, ph, NAVY);
  para(s, [{ text: "4. La prévision", options: { bold: true, color: AMBER, fontSize: 14, breakLine: true } },
    { text: "Les 24 prix du lendemain sont envoyés avant l'enchère de 12h.", options: { color: WHITE } }],
    { x: c3x + 0.17, y: bot - ph + 0.1, w: c3w - 0.34, h: ph - 0.15, fontSize: 12.5 });
  para(s, "Les 9 références naïves, le LEAR avec les données retenues, une forêt aléatoire et des combinaisons de deux modèles ont aussi été comparés sur la validation. La combinaison des trois modèles est la meilleure dans les deux pays.",
    { x: 0.6, y: 6.32, w: 12.15, h: 0.6, fontSize: 12.5, italic: true, color: MUTED });
  s.addNotes("Modélisation (environ 1 min 15). Voici comment le modèle final est construit. D'abord le protocole, représenté en haut. Tous les choix sont faits sur une année de validation, puis figés. Le test mesure ensuite l'erreur sur deux ans sans revenir sur ces choix. Chaque jour, les modèles s'entraînent seulement sur le passé, comme en usage réel. Étape 1 : choisir les données. Chaque source est ajoutée seule au modèle linéaire et gardée si elle réduit l'erreur d'au moins 0,5 %, ou si la baisse est statistiquement significative. Étape 2 : entraîner trois modèles différents sur ces données. Le LEAR est le modèle de référence de la littérature : 24 régressions LASSO, une par heure, qui choisissent elles-mêmes leurs variables. LightGBM empile de petits arbres de décision qui corrigent chacun les erreurs des précédents, ce qui capte les seuils, par exemple le moment où le gaz devient nécessaire. Le réseau de neurones prévoit les 24 heures d'un coup. Étape 3 : les combiner. Pour chaque heure, le poids d'un modèle est l'inverse de son erreur moyenne sur les 7 derniers jours connus, donc le modèle qui s'est le moins trompé récemment compte le plus. Les trois modèles ne se trompent pas les mêmes jours. Le LEAR sait extrapoler au-delà des prix déjà vus, les arbres non. Étape 4 : on obtient les 24 prix, envoyés avant midi. Nous avons aussi comparé les 9 naïfs, le LEAR avec les données retenues, une forêt aléatoire et des combinaisons de deux modèles. Le trio est le meilleur en validation dans les deux pays.");
}

// ---------- 6. Évaluation ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "05", "Évaluation : le modèle final bat le LEAR de base et les 9 naïfs");
  const d = img(s, "mae_test.png", 0.45, 1.25, { w: 8.45 });
  para(s, "Erreur absolue moyenne (MAE) sur les 728 jours de test, du 01/11/2024 au 29/10/2026. Le modèle final est en ambre et les références naïves en gris.",
    { x: 0.6, y: 1.25 + d.h + 0.03, w: 8.3, h: 0.5, fontSize: 11, italic: true, color: MUTED });
  const sx = 9.25, sw = 3.5;
  stat(s, sx, 1.3, sw, "11,9 / 14,2", "€/MWh. C'est l'erreur moyenne au test, en Allemagne et en France.", { color: AMBERD, fill: AMBERL });
  stat(s, sx, 2.6, sw, "−21 % / −15 %", "d'erreur par rapport au LEAR de base. Le test de Diebold-Mariano montre que ce gain n'est pas dû au hasard (p < 0,001).", { h: 1.45, smallSize: 11.5 });
  stat(s, sx, 4.17, sw, "−55 % / −36 %", "d'erreur par rapport au meilleur naïf, une régression autorégressive horaire.");
  stat(s, sx, 5.47, sw, "R² 0,87 / 0,89", "Le RMSE vaut 23,2 et 20,0 €/MWh. Les gains restent significatifs avec la correction de Holm.", { h: 1.48, smallSize: 11.5 });
  s.addNotes("Évaluation (environ 1 min). Sur les deux ans de test, le modèle final se trompe en moyenne de 11,9 €/MWh en Allemagne et de 14,2 en France. C'est 21 % et 15 % de moins que le LEAR de base, et 55 % et 36 % de moins que la meilleure référence naïve, une régression autorégressive horaire. Nous montrons les neuf naïfs, pas seulement le meilleur. La MAE est notre critère principal, car elle est moins sensible aux pics que le RMSE. Nous rapportons aussi le RMSE, le R² et la valeur économique, qu'on verra plus loin. Le test de Diebold-Mariano compare les erreurs jour par jour et indique si l'écart est trop grand pour venir du hasard. Ici, p est inférieur à 0,001, et les gains restent significatifs après la correction de Holm, qui tient compte du grand nombre de comparaisons. Les modèles seuls sont proches les uns des autres, et c'est leur combinaison qui gagne. Le classement de validation prédit bien celui du test, avec une corrélation de rang de 0,93 à 0,99, ce qui montre que nos choix n'ont pas été faits par chance.");
}

// ---------- 7. Quelles données comptent, et pourquoi ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "06", "Sources : pourquoi certaines aident et d'autres non");
  const d = img(s, "sources.png", 0.45, 1.25, { h: 4.75 });
  para(s, "Baisse de l'erreur de validation quand chaque source est ajoutée seule au LEAR. Les sources en couleur sont retenues par la règle.",
    { x: 0.6, y: 1.25 + d.h + 0.05, w: d.w - 0.1, h: 0.5, fontSize: 11, italic: true, color: MUTED });
  para(s, "Les explications à droite sont notre interprétation des gains mesurés.",
    { x: 0.6, y: 1.25 + d.h + 0.55, w: d.w - 0.1, h: 0.3, fontSize: 11, italic: true, color: MUTED });
  const x = 0.45 + d.w + 0.3, w = 12.75 - x;
  let y = 1.3;
  card(s, x, y, w, 0.62, NAVY);
  para(s, "Une source aide quand elle apporte, avant 12h, une information nouvelle sur le jour J.",
    { x: x + 0.18, y: y + 0.06, w: w - 0.36, h: 0.5, fontSize: 13, bold: true, color: WHITE, valign: "middle" });
  y += 0.72;
  const blocks = [
    ["Les prix suisse et britannique (+4 à +8 %)", "La Suisse et la Grande-Bretagne sont hors du couplage européen et fixent leur prix du lendemain dès le matin. Ce prix intègre déjà la météo, les pannes et le coût du gaz du jour J. Le modèle lit donc la réponse d'un marché voisin au lieu de la reconstruire.", AMBERL],
    ["Les prévisions des voisins (+2 % en Allemagne, +7 % en France)", "Les marchés européens sont couplés, et la dernière centrale appelée peut se trouver chez un voisin. Le vent et le soleil prévus chez eux changent donc le prix local.", LIGHT],
    ["Pourquoi d'autres sources n'aident pas", "Le charbon, le Brent et les stocks de gaz bougent peu d'un jour à l'autre, et leur effet passe déjà par le prix de la veille et par le prix du gaz. Les flux d'électricité ne sont connus qu'avec deux jours de retard et découlent des prix plus qu'ils ne les expliquent. Une source sans information nouvelle ajoute surtout du bruit.", LIGHT],
    ["Pourquoi la France diffère de l'Allemagne", "Le prix français dépend beaucoup de la disponibilité du nucléaire et des capacités d'échange. Les indisponibilités annoncées et le flow-based n'aident donc qu'en France. En Allemagne, l'éolien et le solaire dominent, et ils sont déjà prévus.", LIGHT],
  ];
  blocks.forEach(([t, b, f]) => {
    y += textCard(s, x, y, w, t, b, { fill: f, size: 11 }) + 0.08;
  });
  s.addNotes("Quelles sources comptent, et pourquoi (environ 1 min 15). Le graphique montre la baisse d'erreur quand chaque source est ajoutée seule. Le principe qui ressort est simple : une source aide quand elle apporte, avant midi, une information nouvelle sur le jour même. Les prix suisse et britannique sont les plus utiles. Ces deux pays sont hors du couplage européen et fixent leur prix du lendemain le matin, avant notre enchère. Leur prix contient déjà ce que les acteurs savent du lendemain : la météo, les pannes, le gaz. Viennent ensuite les prévisions de consommation, de vent et de soleil des pays voisins, car avec le couplage, la dernière centrale appelée peut être chez un voisin. À l'inverse, beaucoup de sources n'apportent rien : sur 23 essais, la règle en écarte 15 en Allemagne et 10 en France. Notre explication : le charbon, le pétrole ou les stocks de gaz bougent lentement, et leur effet est déjà dans le prix de la veille et dans le prix du gaz. Les flux arrivent avec deux jours de retard et sont plutôt une conséquence des prix. Enfin, certaines sources n'aident qu'en France, comme les indisponibilités des centrales et les capacités d'échange, ce qui est cohérent avec le poids du nucléaire dans le prix français. Ces gains sont mesurés sur le LEAR.");
}

// ---------- 8. Interprétation et valeur économique ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "07", "Interprétation : sur quoi s'appuie le modèle, et ce qu'il rapporte");
  const a = img(s, "importance.png", 0.45, 1.25, { w: 7.75 });
  img(s, "batterie.png", 0.45, 1.25 + a.h + 0.05, { h: 6.95 - (1.25 + a.h + 0.05) });
  const x = 8.6, w = 4.15;
  const h1 = textCard(s, x, 1.3, w, "Sur quoi s'appuie le modèle ?", "En Allemagne, l'éolien et le solaire prévus comptent le plus (34 % pour le LEAR, 25 % pour LightGBM), car c'est le marché le plus dépendant des renouvelables. En France, les prix passés viennent en premier, puis le prix suisse (21 %) et le prix britannique. Le charbon, le Brent et le CO2 comptent très peu.", { size: 12 });
  textCard(s, x, 1.3 + h1 + 0.15, w, "Ce que la prévision rapporte", "Une batterie de 4 heures fait un cycle par jour, planifié la veille avec la prévision. Elle capte 97,9 % (Allemagne) et 94,9 % (France) du gain obtenu avec une prévision parfaite, contre 96,9 % et 92,9 % avec le LEAR de base. Le gain est moins que proportionnel, car la batterie a surtout besoin de savoir quelles heures sont les moins chères et les plus chères, ce que même un naïf retrouve souvent.", { size: 12, fill: AMBERL });
  s.addNotes("Interprétation et valeur économique (environ 1 min). Pour interpréter le modèle, nous mesurons l'importance de chaque groupe de variables, par permutation pour le LEAR et par valeurs SHAP pour LightGBM. Les deux méthodes concordent. En Allemagne, l'éolien et le solaire prévus sont le premier facteur, car c'est le marché le plus dépendant des renouvelables. En France, les prix passés dominent, puis les prix suisse et britannique. Le charbon, le Brent ou le CO2 comptent très peu, ce qui confirme les résultats de la sélection des sources. L'importance dit sur quoi le modèle s'appuie, pas ce qu'on perdrait sans une source, car deux sources proches peuvent se remplacer. Côté valeur économique, une batterie de 4 heures pilotée par notre prévision capte 97,9 % du gain maximal en Allemagne et 94,9 % en France, mieux que le LEAR de base et que tous les naïfs. Le gain est moins que proportionnel à la baisse d'erreur, car la batterie a surtout besoin de connaître l'heure la moins chère et l'heure la plus chère, pas le niveau exact du prix. Une prévision plus précise n'a donc pas toujours plus de valeur.");
}

// ---------- 9. Discussion ----------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  header(s, "08", "Discussion : ce qui a marché, ce qui n'a pas marché");
  const d = img(s, "semaine.png", 0.45, 1.22, { w: 7.3 });
  para(s, "Allemagne, semaine du 27/04/2026 (test) : prix réels et prix prévus la veille.",
    { x: 0.6, y: 1.22 + d.h, w: 7.1, h: 0.28, fontSize: 10.5, italic: true, color: MUTED });
  const x = 8.0, w = 4.75, ch = 1.22 + d.h + 0.28 - 1.3;
  card(s, x, 1.3, w, ch, NAVY);
  para(s, [
    { text: "Test de robustesse (2021-2023) — ce n'est pas un modèle à utiliser", options: { bold: true, color: AMBER, breakLine: true } },
    { text: "Nous avons rejoué toute la procédure comme si nous étions en juillet 2021 : mêmes sources candidates, mêmes modèles candidats, et choix faits sur la seule validation de 2020-2021. Le modèle ainsi choisi a ensuite affronté la crise de l'énergie, imprévisible à l'époque. Erreur moyenne au test, Allemagne / France :", options: { color: WHITE, breakLine: true } },
    { text: "modèle choisi par la procédure 19,1 / 19,0", options: { color: WHITE, bold: true, bullet: { indent: 12 }, breakLine: true } },
    { text: "LEAR de base 25,3 / 24,8", options: { color: ICE, bullet: { indent: 12 }, breakLine: true } },
    { text: "meilleur naïf 39,8 / 32,4 et naïf J-1 45,8 / 36,7", options: { color: ICE, bullet: { indent: 12 }, breakLine: true } },
    { text: "La méthode réduit l'erreur de 24 % et 23 % par rapport au LEAR de base, alors que la validation de 2020-2021 était calme.", options: { color: WHITE } },
  ], { x: x + 0.18, y: 1.42, w: w - 0.36, h: ch - 0.2, fontSize: 12, paraSpaceAfter: 4 });
  const cy = 1.22 + d.h + 0.45;
  const col = (cx, title, color, items) => {
    para(s, title, { x: cx, y: cy, w: 6.0, h: 0.35, fontSize: 15, bold: true, color });
    para(s, bullets(items, 12, 3), { x: cx, y: cy + 0.4, w: 5.95, h: 6.98 - cy - 0.4 });
  };
  col(0.6, "Ce qui a marché", "2E7D32", [
    ["Combiner les modèles", " réduit l'erreur, car le LEAR, LightGBM et le réseau ne se trompent pas les mêmes jours"],
    ["Les signaux du matin", ", comme les prix suisse et britannique, apportent le plus gros gain"],
    ["Le LEAR", ", un modèle linéaire, reste le meilleur modèle seul en validation"],
    ["Le protocole est fiable", ", car le classement de validation prédit celui du test (corrélation de rang de 0,93 à 0,99)"],
  ]);
  col(6.75, "Ce qui n'a pas marché", "B23B1E", [
    ["Les chutes extrêmes", " restent imprévisibles. Le 1er mai 2026, le prix est tombé à −499 €/MWh, et le modèle prévoyait environ −140"],
    ["La forêt aléatoire", " lisse les pics et fait moins bien que le boosting"],
    ["Les arbres", " ne prévoient pas au-delà des prix déjà vus, ce qui les pénalise en crise"],
    ["En France", ", la corrélation entre le prix et la consommation prévue est passée de 0,62 en 2025 à 0,02 en 2026"],
  ]);
  s.addNotes("Discussion (environ 1 min 15). Ce qui a marché. Combiner les modèles, car leurs erreurs sont différentes et se compensent. Les signaux publiés le matin, comme les prix suisse et britannique. Et un modèle linéaire bien construit, le LEAR, qui reste le meilleur modèle seul malgré la non-linéarité. Le protocole est fiable, car le classement de validation prédit bien celui du test. Ce qui n'a pas marché. Aucun modèle ne prévoit les chutes extrêmes, comme -499 €/MWh le 1er mai 2026 à midi, un jour férié très ensoleillé, visible sur le graphique. La forêt aléatoire lisse trop les pics. Les arbres ne savent pas prévoir au-delà des prix déjà vus, ce qui pèse en crise. En France, en 2026, le prix ne suit presque plus la consommation prévue. Cette dérive justifie de réentraîner les modèles en continu. À droite, le test de robustesse. Notre modèle récent a été choisi et testé sur une période assez stable. Nous voulions savoir si la procédure de choix tient quand le marché change brutalement. Nous nous sommes donc placés en juillet 2021, sans rien savoir de la crise à venir. Nous avons rejoué toute la procédure avec les seules données de l'époque : mêmes sources candidates, mêmes modèles candidats, choix faits sur la validation de 2020-2021. Le modèle ainsi choisi a ensuite été testé sur la crise de l'énergie de 2021-2023, quand le gaz a été multiplié par dix. Ce n'est pas un modèle à utiliser aujourd'hui, car il n'a appris que sur des données d'avant 2021. C'est un test de la méthode. Elle réduit l'erreur de 23 à 24 % par rapport au LEAR de base, et de plus de 40 % par rapport au naïf J-1, alors que la validation s'était faite sur une période calme.");
}

// ---------- 10. Conclusion ----------
{
  const s = pres.addSlide({ masterName: "DARK" });
  para(s, "Conclusion", { x: 0.7, y: 0.55, w: 8, h: 0.7, fontSize: 36, bold: true, color: WHITE });
  para(s, "À retenir", { x: 0.7, y: 1.5, w: 5.8, h: 0.4, fontSize: 17, bold: true, color: AMBER });
  para(s, bullets([
    "Notre modèle se trompe de 11,9 €/MWh en Allemagne et de 14,2 en France, soit 15 à 21 % de moins que le LEAR de base et 36 à 55 % de moins que le meilleur naïf",
    "Les données comptent plus que la complexité du modèle. Les prix suisse et britannique, connus le matin, apportent le plus gros gain",
    "Aucun modèle seul ne suffit. La combinaison du LEAR, de LightGBM et d'un réseau de neurones est la meilleure",
    "La précision se traduit en argent, mais moins que proportionnellement. La batterie capte 97,9 % du gain maximal en Allemagne",
  ], 15, 10, WHITE), { x: 0.7, y: 2.0, w: 5.9, h: 4.1 });
  card(s, 7.0, 1.45, 5.75, 4.65, NAVY2);
  para(s, "Pistes d'amélioration", { x: 7.25, y: 1.6, w: 5.3, h: 0.4, fontSize: 17, bold: true, color: AMBER });
  para(s, bullets([
    "Refaire la sélection des sources chaque année, car elle reste ici figée pendant deux ans",
    "Régler le réseau de neurones et tester d'autres architectures (NBEATSx, LSTM, modèles de fondation)",
    "Prévoir des intervalles plutôt qu'un seul prix, pour mieux gérer les pics et les prix négatifs",
    "Entraîner le modèle à bien classer les heures, ce qui compte le plus pour une batterie",
    "Si la Suisse rejoint le couplage européen, son prix ne sera plus connu avant l'enchère, et le modèle perdra sa meilleure source",
  ], 13.5, 8, WHITE), { x: 7.25, y: 2.15, w: 5.3, h: 3.9 });
  para(s, [
    { text: "Références. ", options: { bold: true } },
    { text: "Lago, Marcjasz, De Schutter et Weron (2021), Applied Energy (epftoolbox). Jędrzejewski, Lago, Marcjasz et Weron (2022), IEEE Power and Energy Magazine. Diebold et Mariano (1995). Ke et al. (2017), LightGBM. Lundberg et Lee (2017), SHAP. Données : energy-charts.info (Fraunhofer ISE, CC BY 4.0), ENTSO-E, JAO, LCCC, regelleistung.net, EEX, RTE, GIE AGSI+, OpenHolidays, Yahoo Finance. Un assistant d'IA (Claude) a servi de partenaire de travail pour le code et la rédaction." },
  ], { x: 0.7, y: 6.3, w: 12.0, h: 0.95, fontSize: 10, color: ICE });
  s.addNotes("Conclusion (environ 1 min). Trois messages. Premièrement, nous faisons nettement mieux que les références : 11,9 et 14,2 €/MWh d'erreur, soit 15 à 21 % de moins que le LEAR de base, avec un protocole où tous les choix sont faits avant le test. Deuxièmement, les données comptent plus que la complexité du modèle. Les prix suisse et britannique, publiés le matin, apportent le plus gros gain. Troisièmement, combiner des modèles différents fonctionne mieux que chercher un modèle unique parfait, et la précision se traduit en valeur économique, mais moins que proportionnellement. Nos limites : une seule année de validation, des sources figées pendant deux ans, un réseau de neurones non réglé faute de temps de calcul, et pas de prévision par intervalles. En usage réel, nous referions la sélection chaque année. Merci, nous prenons vos questions.");
}

pres.writeFile({ fileName: OUTF }).then(f => console.log("écrit :", f));
