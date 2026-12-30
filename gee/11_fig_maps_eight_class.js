// 11_fig_maps_eight_class.js: example maps of Fig. 6 (run 21 Dec 2026 from the Code Editor page context).
// Paste the content of results/lc8_map_model_folded.json (analysis/lc8_map_model.py) as M below.
var M = /* paste JSON here */ null;
var W = {draa: [-6.2, 30.0, -5.6, 30.5], maradi: [6.9, 13.3, 7.5, 13.8]};
var BANDS = ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'];
var start = ee.Date.fromYMD(2018, 1, 1), end = start.advance(1, 'year');
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function feats(reg) {
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(reg).filterDate(start, end)
    .linkCollection(cs, ['cs_cdf'])
    .map(function (i) { return i.select(BANDS).divide(10000).updateMask(i.select('cs_cdf').gte(0.6)).copyProperties(i, ['system:time_start']); });
  var idx = s2.map(function (img) {
    var b = {BLUE: img.select('B2'), RED: img.select('B4'), NIR: img.select('B8'), SWIR1: img.select('B11')};
    return ee.Image.cat([img.normalizedDifference(['B8','B4']).rename('NDVI'),
      img.expression('(2*NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2', b).rename('MSAVI'),
      img.expression('1.5*(NIR-RED)/(NIR+RED+0.5)', b).rename('SAVI'),
      img.normalizedDifference(['B8','B11']).rename('NDMI'),
      img.expression('((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))', b).rename('BSI')]); });
  var f2 = idx.reduce(ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.stdDev(), '', true));
  var med = s2.median();
  var aef = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterDate(start, end).filterBounds(reg).mosaic();
  return {F3: ee.Image.cat([med.rename(BANDS.map(function (b) { return b + '_med'; })), f2]).float(), F4: aef, rgb: med.select(['B4','B3','B2'])};
}
function classify(img, m) {   // argmax of the folded linear scores
  var scores = m.W.map(function (w, k) {
    return img.select(m.cols).multiply(ee.Image.constant(w)).reduce(ee.Reducer.sum()).add(m.b[k])
      .rename('s').addBands(ee.Image.constant(k).toByte().rename('c')); });
  return ee.ImageCollection(scores).qualityMosaic('s').select('c');
}
var PAL = ['d9b37c','7f7f7f','f6e8b1','1a7a3a','9c6b30','b8d98a','e377c2','d62728'];   // soil..developed
Object.keys(W).forEach(function (k) {
  var reg = ee.Geometry.Rectangle(W[k], null, false), f = feats(reg);
  print(k + ' rgb', f.rgb.visualize({min: 0.02, max: 0.35, gamma: 1.3}).getThumbURL({region: reg, dimensions: 1000, format: 'jpg'}));
  print(k + ' F3', classify(f.F3, M.F3).visualize({min: 0, max: 7, palette: PAL}).getThumbURL({region: reg, dimensions: 1000, format: 'png'}));
  print(k + ' F4', classify(f.F4, M.F4).visualize({min: 0, max: 7, palette: PAL}).getThumbURL({region: reg, dimensions: 1000, format: 'png'}));
});
