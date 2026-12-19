// 09_confirm_southern_africa_extraction.js - pre-registered confirmatory replication (osf.io/m4r5y).
// Run 18 Dec 2026 (project premium-ember-498115-f5) from the Code Editor page context, after registration.
// Units: GLanCE V1, Dataset_Code 1-2, End_Year 2018, level-1 classes 3-7, aridity index < 0.65,
// LSIB region Africa, mainland south of 15 S (Madagascar excluded). 1,418 units.
// Features (2018): the same definitions as scripts 05 (F1, F2, F3, AEF), 06 (F6) and 07 (Level-1C).
var REG = ee.Geometry.Rectangle([5, -36, 52, -15]);
var ai = ee.Image('projects/sat-io/open-datasets/global_ai/global_ai_yearly').divide(10000).rename('ai');
var lsib = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017');
var p = ee.FeatureCollection('projects/sat-io/open-datasets/GLANCE/GLANCE_TRAINING_DATA_V1').filterBounds(REG)
  .filter(ee.Filter.inList('Dataset_Code', [1, 2])).filter(ee.Filter.eq('End_Year', 2018))
  .filter(ee.Filter.inList('Glance_Class_ID_level1', [3, 4, 5, 6, 7]));
p = ai.reduceRegions({collection: p, reducer: ee.Reducer.first().setOutputs(['ai']), scale: 1000}).filter(ee.Filter.lt('ai', 0.65));
p = ee.Join.saveFirst('c').apply(p, lsib, ee.Filter.intersects({leftField: '.geo', rightField: '.geo'}))
  .map(function (f) { var c = ee.Feature(f.get('c')); return f.set({country: c.get('country_na'), region: c.get('wld_rgn')}).set('c', null); })
  .filter(ee.Filter.eq('region', 'Africa')).filter(ee.Filter.neq('country', 'Madagascar'));
var Y = 2018, start = ee.Date.fromYMD(Y, 1, 1), end = start.advance(1, 'year');
var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function prep(id) { return ee.ImageCollection(id).filterBounds(REG).filterDate(start, end).linkCollection(cs, ['cs_cdf'])
  .map(function (i) { return i.select(BANDS).divide(10000).updateMask(i.select('cs_cdf').gte(0.6)).copyProperties(i, ['system:time_start']); }); }
function indices(img) { var b = {BLUE: img.select('B2'), RED: img.select('B4'), NIR: img.select('B8'), SWIR1: img.select('B11')};
  return ee.Image.cat([img.normalizedDifference(['B8', 'B4']).rename('NDVI'),
    img.expression('(2*NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2', b).rename('MSAVI'),
    img.expression('1.5*(NIR-RED)/(NIR+RED+0.5)', b).rename('SAVI'),
    img.normalizedDifference(['B8', 'B11']).rename('NDMI'),
    img.expression('((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))', b).rename('BSI')]); }
var s2 = prep('COPERNICUS/S2_SR_HARMONIZED'), idx = s2.map(indices);
var f1 = idx.median().rename(['NDVI_ann', 'MSAVI_ann', 'SAVI_ann', 'NDMI_ann', 'BSI_ann']);
var f2 = idx.reduce(ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.stdDev(), '', true));
var med = s2.median().rename(BANDS.map(function (b) { return b + '_med'; }));
var nclear = s2.select('B4').count().rename('n_clear');
var aef = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterDate(start, end).mosaic();
var annual = s2.median();
var quarters = ee.Image.cat([1, 2, 3, 4].map(function (q) { var c = s2.filterDate(start.advance(3 * (q - 1), 'month'), start.advance(3 * q, 'month'));
  var m = ee.Image(ee.Algorithms.If(c.size().gt(0), c.median().unmask(annual), annual));
  return m.rename(BANDS.map(function (b) { return b + '_q' + q; })).addBands(c.select('B4').count().unmask(0).rename('nclear_q' + q)); }));
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterDate(start, end).filterBounds(REG).filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV')).filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')).select(['VV', 'VH']);
var s1f = s1.reduce(ee.Reducer.median().combine(ee.Reducer.stdDev(), '', true));
var dem = ee.Image('USGS/SRTMGL1_003');
var terrain = dem.rename('elev').addBands(ee.Terrain.slope(dem).rename('slope'));
var l1c = prep('COPERNICUS/S2_HARMONIZED'), ann1 = l1c.median();
var med1 = ann1.rename(BANDS.map(function (b) { return b + '_med_L1C'; }));
var f21 = l1c.map(indices).reduce(ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.stdDev(), '', true)).regexpRename('$', '_L1C');
var q1c = ee.Image.cat([1, 2, 3, 4].map(function (q) { var c = l1c.filterDate(start.advance(3 * (q - 1), 'month'), start.advance(3 * q, 'month'));
  var m = ee.Image(ee.Algorithms.If(c.size().gt(0), c.median().unmask(ann1), ann1));
  return m.rename(BANDS.map(function (b) { return b + '_q' + q + '_L1C'; })); }));
var IMG = ee.Image.cat([f1, f2, med, aef, nclear, quarters, s1f, terrain, med1, f21, q1c]).float();   // 220 bands
var out = IMG.reduceRegions({collection: p.map(function (f) { return f.setGeometry(f.geometry().buffer(15).bounds()); }),
  reducer: ee.Reducer.mean(), scale: 10, tileScale: 4});
Export.table.toDrive({collection: out, description: 'confirm_southern_africa_2018', fileFormat: 'CSV'});
print('Units:', p.size());
