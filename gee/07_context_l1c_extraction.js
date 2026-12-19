// 07_context_l1c_extraction.js — two extra baselines requested by the second independent review (v6).
// Run 17 Dec 2026, project premium-ember-498115-f5, from the Code Editor page context; results were read
// with evaluate() in chunks and joined to the analysis table by Glance_ID.
//
// (a) Spatial-context features (16), from the 2018 Sentinel-2 L2A annual median (Cloud Score+ cs_cdf >= 0.60):
//     focal mean and standard deviation of NDVI, B8 and B11 in square windows of radius 50 m and 150 m (12),
//     and GLCM texture of B8 (3 x 3 window): contrast, entropy, angular second moment, correlation (4).
// (b) Sentinel-2 Level-1C (top of atmosphere) versions of the Level-2A features: annual band medians (10),
//     index statistics p10/p50/p90/stdDev of NDVI, MSAVI, SAVI, NDMI, BSI (20) and quarterly band medians (40),
//     same cloud masking, same quarter fallback to the annual median as in 06_f6_multisensor_extraction.js.
// All features are averaged over the 30 m Landsat footprint (15 m buffer, bounds) at 10 m.

var REG = ee.Geometry.Rectangle([-18, 10, 40, 36]);
var units = ee.FeatureCollection('projects/sat-io/open-datasets/GLANCE/GLANCE_TRAINING_DATA_V1')
  .filterBounds(REG).filter(ee.Filter.inList('Dataset_Code', [1, 2])).filter(ee.Filter.eq('End_Year', 2018));
var Y = 2018, start = ee.Date.fromYMD(Y, 1, 1), end = start.advance(1, 'year');
var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function prep(id) {
  return ee.ImageCollection(id).filterBounds(REG).filterDate(start, end).linkCollection(cs, ['cs_cdf'])
    .map(function (i) { return i.select(BANDS).divide(10000).updateMask(i.select('cs_cdf').gte(0.6))
      .copyProperties(i, ['system:time_start']); });
}
function indices(img) {
  var b = {BLUE: img.select('B2'), RED: img.select('B4'), NIR: img.select('B8'), SWIR1: img.select('B11')};
  return ee.Image.cat([
    img.normalizedDifference(['B8', 'B4']).rename('NDVI'),
    img.expression('(2*NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2', b).rename('MSAVI'),
    img.expression('1.5*(NIR-RED)/(NIR+RED+0.5)', b).rename('SAVI'),
    img.normalizedDifference(['B8', 'B11']).rename('NDMI'),
    img.expression('((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))', b).rename('BSI')]);
}

// (a) context, from Level-2A
var l2a = prep('COPERNICUS/S2_SR_HARMONIZED');
var base = l2a.median();
var src = base.normalizedDifference(['B8', 'B4']).rename('NDVI').addBands(base.select(['B8', 'B11']));
var mv = ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', true);
var ctx = ee.Image.cat([50, 150].map(function (r) {
  return src.reduceNeighborhood({reducer: mv, kernel: ee.Kernel.square(r, 'meters')})
    .regexpRename('$', '_r' + r);
}));
var glcm = base.select('B8').multiply(10000).toInt32().glcmTexture({size: 1})
  .select(['B8_contrast', 'B8_ent', 'B8_asm', 'B8_corr']).rename(['glcm_contrast', 'glcm_ent', 'glcm_asm', 'glcm_corr']);
var CTX = ctx.addBands(glcm).float();

// (b) Level-1C
var l1c = prep('COPERNICUS/S2_HARMONIZED');
var annual = l1c.median();
var med = annual.rename(BANDS.map(function (b) { return b + '_med_L1C'; }));
var f2 = l1c.map(indices).reduce(ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.stdDev(), '', true))
  .regexpRename('$', '_L1C');
var quarters = ee.Image.cat([1, 2, 3, 4].map(function (q) {
  var c = l1c.filterDate(start.advance(3 * (q - 1), 'month'), start.advance(3 * q, 'month'));
  var m = ee.Image(ee.Algorithms.If(c.size().gt(0), c.median().unmask(annual), annual));
  return m.rename(BANDS.map(function (b) { return b + '_q' + q + '_L1C'; }));
}));
var L1C = ee.Image.cat([med, f2, quarters]).float();

function extract(img) {
  return img.reduceRegions({
    collection: units.map(function (f) { return ee.Feature(f.geometry().buffer(15).bounds(), {Glance_ID: f.get('Glance_ID')}); }),
    reducer: ee.Reducer.mean(), scale: 10, tileScale: 4});
}
var outCtx = extract(CTX), outL1C = extract(L1C);
Export.table.toDrive({collection: outCtx, description: 'glance_context_2018', fileFormat: 'CSV'});
Export.table.toDrive({collection: outL1C, description: 'glance_l1c_2018', fileFormat: 'CSV'});
print('Units:', units.size());
