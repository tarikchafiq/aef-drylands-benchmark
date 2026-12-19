// F6 multi-sensor features and GLanCE segment type for the analysis units (reference year 2018).
// Output columns: Glance_ID, Segment_Type, Change, Start_Year, {band}_q{1..4}, nclear_q{1..4},
// VV_median, VV_stdDev, VH_median, VH_stdDev, elev, slope.
// Note: the extraction used in the paper was run interactively in the Code Editor with these settings;
// re-run this script and compare with data/glance_f6_2018.csv before depositing the code.

var YEAR = 2018;
var start = ee.Date.fromYMD(YEAR, 1, 1), end = start.advance(1, 'year');
var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];

// Units: same selection as 05_glance_feature_extraction.js; the F6 table is joined to it by Glance_ID.
var region = ee.Geometry.Rectangle([-18, 10, 40, 36]);
var units = ee.FeatureCollection('projects/sat-io/open-datasets/GLANCE/GLANCE_TRAINING_DATA_V1')
  .filterBounds(region)
  .filter(ee.Filter.inList('Dataset_Code', [1, 2]))
  .filter(ee.Filter.eq('End_Year', YEAR));

// Sentinel-2 L2A harmonised, Cloud Score+ cs_cdf >= 0.60.
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterDate(start, end).filterBounds(region)
  .linkCollection(cs, ['cs_cdf'])
  .map(function (im) { return im.updateMask(im.select('cs_cdf').gte(0.60)).select(BANDS).divide(10000)
    .copyProperties(im, ['system:time_start']); });

var annual = s2.median();
var quarters = ee.Image.cat([1, 2, 3, 4].map(function (q) {
  var c = s2.filterDate(start.advance(3 * (q - 1), 'month'), start.advance(3 * q, 'month'));
  var med = c.median();
  // Empty quarter: fall back to the annual median.
  med = ee.Image(ee.Algorithms.If(c.size().gt(0), med.unmask(annual), annual));
  var n = c.select('B4').count().unmask(0).rename('nclear_q' + q);
  return med.rename(BANDS.map(function (b) { return b + '_q' + q; })).addBands(n);
}));

// Sentinel-1 GRD IW, VV and VH in dB.
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterDate(start, end).filterBounds(region)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .select(['VV', 'VH']);
// COPERNICUS/S1_GRD is already in dB; output bands VV_median, VV_stdDev, VH_median, VH_stdDev.
var s1f = s1.reduce(ee.Reducer.median().combine(ee.Reducer.stdDev(), '', true));

var dem = ee.Image('USGS/SRTMGL1_003');
var terrain = dem.rename('elev').addBands(ee.Terrain.slope(dem).rename('slope'));

var stack = quarters.addBands(s1f).addBands(terrain);

// Mean over the 30 m Landsat footprint (15 m buffer, bounding box) at 10 m.
var feats = units.map(function (f) {
  var geom = f.geometry().buffer(15).bounds();
  var v = stack.reduceRegion({reducer: ee.Reducer.mean(), geometry: geom, scale: 10, tileScale: 4});
  return ee.Feature(null, v).copyProperties(f, ['Glance_ID', 'Segment_Type', 'Change', 'Start_Year']);
});

Export.table.toDrive({collection: feats, description: 'glance_f6_2018', folder: 'aef_arid', fileFormat: 'CSV'});
