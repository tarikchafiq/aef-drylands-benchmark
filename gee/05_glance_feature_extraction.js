// 05_glance_feature_extraction.js — extraction used for the final analysis (run 12 Dec 2026,
// project premium-ember-498115-f5). Code Editor script; the run itself used the same calls
// from the page context and read the results with evaluate() in chunks of 400 units.
//
// Reference units: GLanCE training data (Stanimirova et al., 2023), in-house interpreted
// sources only (Dataset_Code 1 and 2), segments extending to 2018 (End_Year == 2018),
// Africa (LSIB wld_rgn == 'Africa'), aridity index < 0.65 (Zomer et al., 2022).
// Features: 2018, averaged over the 30 m Landsat footprint (15 m buffer, bounds).

var REG = ee.Geometry.Rectangle([-18, 10, 40, 36]);
var ai = ee.Image('projects/sat-io/open-datasets/global_ai/global_ai_yearly').divide(10000).rename('ai');
var lsib = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017');

var pts = ee.FeatureCollection('projects/sat-io/open-datasets/GLANCE/GLANCE_TRAINING_DATA_V1')
  .filterBounds(REG)
  .filter(ee.Filter.inList('Dataset_Code', [1, 2]))
  .filter(ee.Filter.eq('End_Year', 2018));
pts = ai.reduceRegions({collection: pts, reducer: ee.Reducer.first().setOutputs(['ai']), scale: 1000})
  .filter(ee.Filter.lt('ai', 0.65));
pts = ee.Join.saveFirst('c').apply(pts, lsib, ee.Filter.intersects({leftField: '.geo', rightField: '.geo'}))
  .map(function (f) { var c = ee.Feature(f.get('c'));
    var name = ee.String(c.get('country_na'));
    // The study treats Morocco as a single unit: LSIB 'Western Sahara' is recorded as 'Morocco'.
    name = ee.String(ee.Algorithms.If(name.equals('Western Sahara'), 'Morocco', name));
    return f.set({country: name, region: c.get('wld_rgn')}).set('c', null); })
  .filter(ee.Filter.eq('region', 'Africa'));

var Y = 2018, start = ee.Date.fromYMD(Y, 1, 1), end = start.advance(1, 'year');
var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
var aef = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterDate(start, end).mosaic();
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(REG).filterDate(start, end)
  .linkCollection(cs, ['cs_cdf'])
  .map(function (i) { return i.select(BANDS).divide(10000).updateMask(i.select('cs_cdf').gte(0.6))
    .copyProperties(i, ['system:time_start']); });
var idx = s2.map(function (img) {
  var b = {BLUE: img.select('B2'), RED: img.select('B4'), NIR: img.select('B8'), SWIR1: img.select('B11')};
  return ee.Image.cat([
    img.normalizedDifference(['B8', 'B4']).rename('NDVI'),
    img.expression('(2*NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2', b).rename('MSAVI'),
    img.expression('1.5*(NIR-RED)/(NIR+RED+0.5)', b).rename('SAVI'),
    img.normalizedDifference(['B8', 'B11']).rename('NDMI'),
    img.expression('((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))', b).rename('BSI')]);
});
var f1 = idx.median().rename(['NDVI_ann', 'MSAVI_ann', 'SAVI_ann', 'NDMI_ann', 'BSI_ann']);
var f2 = idx.reduce(ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.stdDev(), '', true));
var med = s2.median().rename(BANDS.map(function (b) { return b + '_med'; }));
var nclear = s2.select('B4').count().rename('n_clear');
var FEAT = ee.Image.cat([f1, f2, med, aef, nclear]).float();

var out = FEAT.reduceRegions({
  collection: pts.map(function (f) { return f.setGeometry(f.geometry().buffer(15).bounds()); }),
  reducer: ee.Reducer.mean(), scale: 10, tileScale: 4});

Export.table.toDrive({collection: out, description: 'glance_features_2018', fileFormat: 'CSV'});
print('Units:', pts.size());
