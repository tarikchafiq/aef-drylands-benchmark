// Fig. 1b: aridity classes over the southern African replication region (no borders).
// Same asset and thresholds as scripts 05 and 09; same palette as Fig. 1a.
var ai = ee.Image('projects/sat-io/open-datasets/global_ai/global_ai_yearly').divide(10000);
var cls = ee.Image(0).where(ai.lt(0.03), 1)
  .where(ai.gte(0.03).and(ai.lt(0.2)), 2)
  .where(ai.gte(0.2).and(ai.lt(0.65)), 3)
  .where(ai.gte(0.65), 4)
  .updateMask(ai.mask()).selfMask();
var vis = cls.visualize({min: 1, max: 4, palette: ['f3e3b3', 'e0b36a', 'a7c47a', 'd9d9d9']});
var region = ee.Geometry.Rectangle([11, -35.5, 41, -15], null, false);
print(vis.getThumbURL({region: region, dimensions: '1100x754', format: 'png', crs: 'EPSG:4326'}));
// Save the PNG as figures/final_v9/map_raw_southern_africa.png, then run analysis/make_fig1_with_replication.py
