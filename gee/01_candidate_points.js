/**
 * 01_candidate_points.js
 * Generates candidate points for photo-interpretation in each AOI.
 *
 * Design choice: the stratification layer must be independent of BOTH feature
 * sets under comparison, otherwise the sample favours one of them. We therefore
 * stratify on ESA WorldCover v200 (2021) only to spread points across land-cover
 * types; labels are NOT taken from WorldCover — every point is labelled by two
 * interpreters on very-high-resolution imagery (Google Earth historical imagery /
 * Esri Wayback) for the reference year.
 *
 * Output: one CSV per AOI with point_id, site, task, lon, lat, wc_stratum.
 */

var YEAR = 2023;
var SITES = {
  draa_middle: {task: 'oasis', geom: ee.Geometry.Rectangle([-6.00, 29.90, -5.50, 30.50])},
  tafilalet:   {task: 'oasis', geom: ee.Geometry.Rectangle([-4.45, 31.15, -4.10, 31.55])},
  skoura:      {task: 'oasis', geom: ee.Geometry.Rectangle([-6.70, 30.98, -6.45, 31.15])},
  ferlo_sn:    {task: 'sahel', geom: ee.Geometry.Rectangle([-15.60, 15.70, -15.00, 16.20])},
  oudalan_bf:  {task: 'sahel', geom: ee.Geometry.Rectangle([-0.60, 14.20, 0.00, 14.60])},
  fakara_ne:   {task: 'sahel', geom: ee.Geometry.Rectangle([2.40, 13.30, 2.90, 13.70])}
};

var POINTS_PER_STRATUM = 150; // oversample; uncertain points are discarded after interpretation
var SEED = 42;

var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').rename('wc_stratum');

Object.keys(SITES).forEach(function (name) {
  var s = SITES[name];
  var pts = wc.stratifiedSample({
    numPoints: POINTS_PER_STRATUM,
    classBand: 'wc_stratum',
    region: s.geom,
    scale: 10,
    seed: SEED,
    geometries: true,
    tileScale: 4
  }).randomColumn('rnd', SEED).map(function (f) {
    var c = f.geometry().coordinates();
    return f.set({
      site: name,
      task: s.task,
      lon: c.get(0),
      lat: c.get(1),
      point_id: ee.String(name).cat('_').cat(ee.Number(f.get('rnd')).multiply(1e9).toInt().format())
    });
  });

  Export.table.toDrive({
    collection: pts,
    description: 'candidates_' + name,
    folder: 'aef_arid',
    fileFormat: 'CSV',
    selectors: ['point_id', 'site', 'task', 'lon', 'lat', 'wc_stratum']
  });

  Map.addLayer(pts, {color: 'yellow'}, 'candidates ' + name, false);
});

Map.setCenter(-5.8, 30.2, 9);
