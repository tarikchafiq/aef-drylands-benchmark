// 01_candidate_points_v2.js — candidate points for photo-interpretation (T1/T2 states, T3 change)
// Stratification uses ESA WorldCover 2021 only to spread points; labels come from interpretation.
// T3 candidates: balanced between high AEF change, high MSAVI change, both, and neither,
// so that the change sample favours neither feature family.
var SEED = 42, PER_STRATUM = 60, T3_PER_SITE = 100;
var SITES = [
  ['draa_middle', 'oasis', [-6.00, 29.90, -5.50, 30.50]],
  ['tafilalet',   'oasis', [-4.45, 31.15, -4.10, 31.55]],
  ['skoura',      'oasis', [-6.70, 30.98, -6.45, 31.15]],
  ['ferlo_sn',    'sahel', [-15.60, 15.70, -15.00, 16.20]],
  ['oudalan_bf',  'sahel', [-0.60, 14.20, 0.00, 14.60]],
  ['fakara_ne',   'sahel', [2.40, 13.30, 2.90, 13.70]]
];
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
// Oasis zone: within 2 km of WorldCover tree (10), grass (30) or cropland (40) pixels
var veg = wc.eq(10).or(wc.eq(30)).or(wc.eq(40)).selfMask();
var oasisZone = veg.focalMax({radius: 2000, units: 'meters'}).unmask(0).gt(0);

function aef(y) {
  var c = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
    .filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1));
  return c.mosaic().setDefaultProjection(c.first().select(0).projection());
}
var dcos = ee.Image(1).subtract(aef(2018).multiply(aef(2023)).reduce('sum')).rename('dcos');
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function msavi(y, geom) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(geom)
    .filterDate(ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1))
    .linkCollection(cs, ['cs_cdf'])
    .map(function (i) {
      var r = i.select(['B4', 'B8']).divide(10000).updateMask(i.select('cs_cdf').gte(0.6));
      return r.expression('(2*N+1-sqrt((2*N+1)**2-8*(N-R)))/2', {N: r.select('B8'), R: r.select('B4')});
    }).median();
}

var all = ee.FeatureCollection([]);
SITES.forEach(function (s) {
  var name = s[0], task = s[1], g = ee.Geometry.Rectangle(s[2]);
  var zone = task === 'oasis' ? oasisZone : ee.Image(1);
  var strat = wc.updateMask(zone).rename('stratum');
  var st = strat.stratifiedSample({numPoints: PER_STRATUM, classBand: 'stratum', region: g,
    scale: 10, seed: SEED, geometries: true, tileScale: 8})
    .map(function (f) { return f.set({site: name, task: task, kind: 'state'}); });
  // T3
  var dm = msavi(2023, g).subtract(msavi(2018, g)).abs().rename('dm');
  var both = dcos.addBands(dm).updateMask(zone);
  var pc = both.reduceRegion({reducer: ee.Reducer.percentile([90]), geometry: g, scale: 60,
    bestEffort: true, maxPixels: 1e9, tileScale: 8});
  var hiA = both.select('dcos').gt(ee.Number(pc.get('dcos')));
  var hiM = both.select('dm').gt(ee.Number(pc.get('dm')));
  var cls = hiA.add(hiM.multiply(2)).rename('chg').updateMask(zone).toInt();
  var ch = cls.stratifiedSample({numPoints: 0, classBand: 'chg', region: g, scale: 10, seed: SEED + 1,
    geometries: true, tileScale: 8, classValues: [0, 1, 2, 3], classPoints: [34, 25, 25, 16]})
    .map(function (f) { return f.set({site: name, task: task, kind: 'change', stratum: f.get('chg')}); });
  all = all.merge(st).merge(ch);
});

all = all.randomColumn('r', SEED).map(function (f) {
  var c = f.geometry().coordinates();
  return f.set({lon: ee.Number(c.get(0)).format('%.6f'), lat: ee.Number(c.get(1)).format('%.6f')});
});
var rows = all.map(function (f) {
  return ee.Feature(null, {row: ee.List([f.get('site'), f.get('task'), f.get('kind'), f.get('stratum'),
    f.get('lon'), f.get('lat'), ee.Number(f.get('r')).format('%.4f')]).join(',')});
}).aggregate_array('row');
print('N candidates', rows.size());
print('CSV', ee.List(rows).join(';'));
