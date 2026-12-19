// ===== Outil d'étiquetage — AlphaEarth zones arides =====
// Interprète A : tous les points. Interprète B : sous-échantillon de 25 % (r < 0.25), en aveugle.
// Chaque clic est écrit dans la console (ligne LBL) et dans la boîte « Sauvegarde ».
// Pour reprendre après fermeture : coller la sauvegarde dans « Reprendre » puis « Charger ».
var DATA = '__DATA__'; // id,task,kind,lon,lat,r ; …
var CLASSES = {
  oasis: [[0, 'Palmeraie active'], [1, 'Champ abandonné'], [2, 'Reg / sable nu'], [3, 'Bâti'], [4, "Lit d'oued"]],
  sahel: [[0, 'Sol nu / encroûté (dégradé)'], [1, 'Parcours herbacé'], [2, 'Savane arborée / parc'], [3, 'Culture']],
  change: [[1, 'Dégradation / abandon 2018→2023'], [0, 'Stable'], [8, 'Autre changement']]
};
var UNCERTAIN = 9;

var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var BOX = {draa_middle: [-6.00, 29.90, -5.50, 30.50], tafilalet: [-4.45, 31.15, -4.10, 31.55],
  skoura: [-6.70, 30.98, -6.45, 31.15], ferlo_sn: [-15.60, 15.70, -15.00, 16.20],
  oudalan_bf: [-0.60, 14.20, 0.00, 14.60], fakara_ne: [2.40, 13.30, 2.90, 13.70]};
var s2cache = {};
function s2rgb(site, year) {
  var k = site + year;
  if (!s2cache[k]) {
    var g = ee.Geometry.Rectangle(BOX[site]);
    s2cache[k] = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(g)
      .filterDate(year + '-01-01', (year + 1) + '-01-01').linkCollection(cs, ['cs_cdf'])
      .map(function (i) { return i.updateMask(i.select('cs_cdf').gte(0.6)); })
      .select(['B4', 'B3', 'B2']).median().divide(10000);
  }
  return s2cache[k];
}

var pts = [], idx = 0, labels = {}, interp = 'A';
var panel = ui.Panel({style: {width: '330px', padding: '8px'}});
var title = ui.Label('Étiquetage AlphaEarth — zones arides', {fontWeight: 'bold', fontSize: '15px'});
var interpSel = ui.Select({items: ['A', 'B'], value: 'A', onChange: function (v) { interp = v; build(); }});
var info = ui.Label('Chargement des points…');
var hint = ui.Label('', {fontSize: '11px', color: '#555'});
var btnPanel = ui.Panel();
var nav = ui.Panel({layout: ui.Panel.Layout.flow('horizontal')});
var save = ui.Textbox({placeholder: 'Sauvegarde (copiez ce texte de temps en temps)', style: {stretch: 'horizontal'}});
var resume = ui.Textbox({placeholder: 'Reprendre : collez une sauvegarde ici', style: {stretch: 'horizontal'}});
panel.add(title).add(ui.Label('Interprète :')).add(interpSel).add(info).add(hint).add(btnPanel).add(nav)
  .add(ui.Label('Sauvegarde', {fontWeight: 'bold'})).add(save)
  .add(resume).add(ui.Button({label: 'Charger la sauvegarde', onClick: function () {
    try { labels = JSON.parse(resume.getValue()); toNextUnlabelled(); } catch (e) { info.setValue('Sauvegarde illisible'); }
  }}));
ui.root.insert(0, panel);
Map.setOptions('SATELLITE');

nav.add(ui.Button({label: '◀ Précédent', onClick: function () { idx = Math.max(0, idx - 1); show(); }}))
   .add(ui.Button({label: 'Suivant ▶', onClick: function () { idx = Math.min(view().length - 1, idx + 1); show(); }}))
   .add(ui.Button({label: 'Prochain non étiqueté', onClick: toNextUnlabelled}));

function view() { return interp === 'B' ? pts.filter(function (p) { return p.r < 0.25; }) : pts; }
function key(p) { return interp + '|' + p.id; }

function toNextUnlabelled() {
  var v = view();
  for (var i = 0; i < v.length; i++) { if (!labels[key(v[i])]) { idx = i; show(); return; } }
  idx = v.length - 1; show(); info.setValue('Terminé pour l\'interprète ' + interp + ' !');
}

function record(p, value) {
  labels[key(p)] = [value, new Date().toISOString().slice(0, 19)];
  print('LBL;' + interp + ';' + p.id + ';' + value);
  save.setValue(JSON.stringify(labels));
  toNextUnlabelled();
}

function show() {
  var v = view(); if (!v.length) return;
  var p = v[idx];
  var done = v.filter(function (q) { return labels[key(q)]; }).length;
  var lab = labels[key(p)];
  info.setValue('Point ' + (idx + 1) + ' / ' + v.length + ' — ' + p.site + ' — ' +
    (p.kind === 'change' ? 'CHANGEMENT 2018→2023' : 'ÉTAT') + '   (faits : ' + done + ')' +
    (lab ? '   ✔ déjà : ' + lab[0] : ''));
  hint.setValue(p.kind === 'change'
    ? 'Comparez les couches « S2 2018 » et « S2 2023 » (cases à cocher en haut à droite de la carte) ; l’image satellite de fond sert de contexte.'
    : 'Classez le carré rouge (pixel de 10 m). Si l’image de fond contredit « S2 2023 », choisissez Incertain.');
  btnPanel.clear();
  var cl = p.kind === 'change' ? CLASSES.change : CLASSES[p.task];
  cl.forEach(function (c) {
    btnPanel.add(ui.Button({label: c[1], style: {stretch: 'horizontal'}, onClick: function () { record(p, c[0]); }}));
  });
  btnPanel.add(ui.Button({label: 'Incertain', style: {stretch: 'horizontal', color: '#a00'},
    onClick: function () { record(p, UNCERTAIN); }}));
  var pt = ee.Geometry.Point([p.lon, p.lat]);
  var px = ee.Image().paint(pt.buffer(5).bounds(), 0, 2);
  var ctx = ee.Image().paint(pt.buffer(25).bounds(), 0, 1);
  Map.layers().reset();
  var vis = {min: 0, max: 0.3};
  if (p.kind === 'change') {
    Map.addLayer(s2rgb(p.site, 2018), vis, 'S2 2018', false);
    Map.addLayer(s2rgb(p.site, 2023), vis, 'S2 2023', false);
  } else {
    Map.addLayer(s2rgb(p.site, 2023), vis, 'S2 2023', false);
  }
  Map.addLayer(ctx, {palette: ['yellow']}, 'Contexte 50 m');
  Map.addLayer(px, {palette: ['red']}, 'Pixel 10 m');
  Map.setCenter(p.lon, p.lat, 18);
}

function build() { idx = 0; toNextUnlabelled(); }

pts = DATA.split(';').map(function (r) {
  var a = r.split(',');
  return {id: a[0], site: a[0].replace(/_[sc]\d+$/, ''), task: a[1], kind: a[2], lon: +a[3], lat: +a[4], r: +a[5]};
});
// ordre : site, puis états avant changements, puis ordre aléatoire
pts.sort(function (a, b) {
  return a.site < b.site ? -1 : a.site > b.site ? 1 : a.kind < b.kind ? 1 : a.kind > b.kind ? -1 : a.r - b.r;
});
build();
