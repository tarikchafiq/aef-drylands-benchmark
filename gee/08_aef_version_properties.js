// Prints the version properties of the AlphaEarth Satellite Embedding V1 tiles used in this study
// (2018, study region: Africa north of 10 deg N). Run in the Earth Engine Code Editor and copy the
// printed values into Section 3.3 of the manuscript.
var region = ee.Geometry.Rectangle([-18, 10, 40, 38]);
var col = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filterDate('2018-01-01', '2019-01-01').filterBounds(region);
print('Tiles (2018, study region):', col.size());
['MODEL_VERSION', 'DATASET_VERSION', 'PROCESSING_SOFTWARE_VERSION'].forEach(function (p) {
  print(p, col.aggregate_array(p).distinct());
});
print('Collection properties:', ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').toDictionary());
