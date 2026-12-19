/**
 * 02_extract_features.js
 * Extracts, at every labelled reference point, the five feature sets compared
 * in the study, for the same reference year:
 *
 *   F1 IDX-ANN   annual median of 5 indices (NDVI, MSAVI, SAVI, NDMI, BSI)          5 features
 *   F2 IDX-TS    per-index p10, p50, p90 and standard deviation                     20 features
 *   F3 S2-FULL   annual median of 10 S2 bands + F2                                  30 features
 *   F4 AEF       AlphaEarth Satellite Embedding, bands A00–A63                      64 features
 *   F5 AEF+IDX   F4 + F2                                                            84 features
 *
 * Plus quality fields: n_clear (number of cloud-free S2 observations).
 *
 * Input: a FeatureCollection asset with the interpreted points (properties:
 * point_id, site, task, class_id, interp_agree [0/1]).
 */

var YEAR = 2023;
var REF_ASSET = 'projects/YOUR_PROJECT/assets/aef_arid_reference_2023'; // <- set this
var S2_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
var CS_THRESHOLD = 0.60;

var start = ee.Date.fromYMD(YEAR, 1, 1);
var end = start.advance(1, 'year');

var ref = ee.FeatureCollection(REF_ASSET).filter(ee.Filter.eq('interp_agree', 1));
var region = ref.geometry().bounds().buffer(2000);

// ---------- AlphaEarth Satellite Embedding (annual, 10 m, unit-length 64-D) ----------
var aefCol = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterDate(start, end)
  .filterBounds(region);
var aefProj = aefCol.first().select(0).projection();
var aef = aefCol.mosaic().setDefaultProjection(aefProj);

// ---------- Sentinel-2 L2A with Cloud Score+ masking ----------
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(region)
  .filterDate(start, end)
  .linkCollection(csPlus, ['cs_cdf'])
  .map(function (img) {
    var clear = img.select('cs_cdf').gte(CS_THRESHOLD);
    return img.select(S2_BANDS).divide(10000).updateMask(clear)
      .copyProperties(img, ['system:time_start']);
  });

function addIndices(img) {
  var b = {
    BLUE: img.select('B2'), RED: img.select('B4'),
    NIR: img.select('B8'), SWIR1: img.select('B11')
  };
  var ndvi = img.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var savi = img.expression('1.5*(NIR-RED)/(NIR+RED+0.5)', b).rename('SAVI');
  var msavi = img.expression(
    '(2*NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2', b).rename('MSAVI');
  var ndmi = img.normalizedDifference(['B8', 'B11']).rename('NDMI');
  var bsi = img.expression(
    '((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE))', b).rename('BSI');
  return ee.Image.cat([ndvi, msavi, savi, ndmi, bsi])
    .copyProperties(img, ['system:time_start']);
}

var idx = s2.map(addIndices);

// F1: annual medians of indices
var f1 = idx.median().rename(['NDVI_ann', 'MSAVI_ann', 'SAVI_ann', 'NDMI_ann', 'BSI_ann']);

// F2: temporal statistics of indices
var f2 = idx.reduce(
  ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.stdDev(), '', true)
); // band names: NDVI_p10, NDVI_p50, NDVI_p90, NDVI_stdDev, ...

// F3 part: annual medians of reflectance bands
var bandMed = s2.median().rename(S2_BANDS.map(function (b) { return b + '_med'; }));

var nClear = s2.select('B4').count().rename('n_clear');

var stack = ee.Image.cat([f1, f2, bandMed, aef, nClear]).float();

var samples = stack.sampleRegions({
  collection: ref,
  properties: ['point_id', 'site', 'task', 'class_id'],
  scale: 10,
  projection: aefProj,
  tileScale: 4,
  geometries: true
}).map(function (f) {
  var c = f.geometry().coordinates();
  return f.set({lon: c.get(0), lat: c.get(1)});
});

Export.table.toDrive({
  collection: samples,
  description: 'features_' + YEAR,
  folder: 'aef_arid',
  fileFormat: 'CSV'
});

print('Reference points kept (interpreter agreement):', ref.size());
print('AEF images for year', YEAR, aefCol.size());
