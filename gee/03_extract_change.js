/**
 * 03_extract_change.js — task T3 (degradation / abandonment as a process)
 *
 * For each change-reference point (photo-interpreted on VHR imagery at T0 and T1:
 * changed = 1 if an active field/palm plot or vegetated rangeland became
 * abandoned/bare between T0 and T1, else 0), export:
 *   - AEF cosine dissimilarity  d_cos = 1 - <e_T0, e_T1>  (embeddings are unit-length)
 *   - Euclidean distance between embeddings
 *   - Differences of S2 index statistics (T1 - T0): NDVI_p50, NDVI_p90, MSAVI_p50, MSAVI_p90, BSI_p50
 *
 * Scores are evaluated without training (ROC-AUC), and with a few-shot classifier
 * on the full difference vectors (see analysis/change_task.py).
 */

var T0 = 2018, T1 = 2023;
var REF_ASSET = 'projects/YOUR_PROJECT/assets/aef_arid_change_2018_2023'; // <- set this
var S2_BANDS = ['B2', 'B4', 'B8', 'B11'];
var CS_THRESHOLD = 0.60;

var ref = ee.FeatureCollection(REF_ASSET).filter(ee.Filter.eq('interp_agree', 1));
var region = ref.geometry().bounds().buffer(2000);

function aefYear(y) {
  var col = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
    .filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1))
    .filterBounds(region);
  return col.mosaic().setDefaultProjection(col.first().select(0).projection());
}

var e0 = aefYear(T0), e1 = aefYear(T1);
var proj = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterBounds(region).first().select(0).projection();

var dot = e0.multiply(e1).reduce(ee.Reducer.sum());
var dCos = ee.Image(1).subtract(dot).rename('aef_dcos');
var dEuc = e0.subtract(e1).pow(2).reduce(ee.Reducer.sum()).sqrt().rename('aef_deuc');
// Full embedding difference vector (for the few-shot classifier)
var dVec = e1.subtract(e0).rename(e0.bandNames().map(function (b) {
  return ee.String('dA').cat(ee.String(b).slice(1));
}));

var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function idxStats(y) {
  var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(region)
    .filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1))
    .linkCollection(csPlus, ['cs_cdf'])
    .map(function (img) {
      var m = img.select('cs_cdf').gte(CS_THRESHOLD);
      var r = img.select(S2_BANDS).divide(10000).updateMask(m);
      var b = {BLUE: r.select('B2'), RED: r.select('B4'), NIR: r.select('B8'), SWIR1: r.select('B11')};
      var ndvi = r.normalizedDifference(['B8', 'B4']).rename('NDVI');
      var msavi = r.expression('(2*NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2', b).rename('MSAVI');
      var bsi = r.expression('((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))', b).rename('BSI');
      return ee.Image.cat([ndvi, msavi, bsi]);
    });
  return s2.reduce(ee.Reducer.percentile([50, 90]));
}

var i0 = idxStats(T0), i1 = idxStats(T1);
var dIdx = i1.subtract(i0)
  .select(['NDVI_p50', 'NDVI_p90', 'MSAVI_p50', 'MSAVI_p90', 'BSI_p50'])
  .rename(['dNDVI_p50', 'dNDVI_p90', 'dMSAVI_p50', 'dMSAVI_p90', 'dBSI_p50']);

var stack = ee.Image.cat([dCos, dEuc, dIdx, dVec]).float();

var out = stack.sampleRegions({
  collection: ref,
  properties: ['point_id', 'site', 'task', 'changed'],
  scale: 10,
  projection: proj,
  tileScale: 4,
  geometries: true
}).map(function (f) {
  var c = f.geometry().coordinates();
  return f.set({lon: c.get(0), lat: c.get(1)});
});

Export.table.toDrive({
  collection: out,
  description: 'change_' + T0 + '_' + T1,
  folder: 'aef_arid',
  fileFormat: 'CSV'
});
