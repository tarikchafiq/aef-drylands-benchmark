// 01_candidate_points_v3.js — procedure actually used (12 Dec 2026) to draw the 2,553 candidates
// in data/candidates.csv. Runs in the Code Editor page context (client JS + ee API).
// Server side: only point sampling (cheap). Selection is done client side with a seeded RNG.
//
// 1. Pools of random points per site (ee.FeatureCollection.randomPoints, seed 42):
//    20,000 per Moroccan site, 4,000 per Sahelian site, with their ESA WorldCover v200 class.
// 2. Oasis zone (Morocco): pool points within 1,500 m of a WorldCover tree (10), grassland (30)
//    or cropland (40) pool point. Strata inside the zone: wc10, wc40, wc20_30, wc50, wc80,
//    bare_near (class 60 within 500 m of vegetation), bare_far (class 60, 500–1,500 m).
//    Quotas: 60 per stratum, 40 for bare_far (all points if fewer).
// 3. Sahel: simple random sample of 300 points per site (WorldCover is ~90% grassland
//    there and cannot spread the sample).
// 4. Change (T3): 600 further random points per site (in the oasis zone for Morocco),
//    sampled for AEF cosine dissimilarity 2018–2023 and |ΔMSAVI| (annual medians, Cloud
//    Score+ ≥ 0.6). Site-level 90th percentiles define four strata; quotas 34 (neither),
//    25 (AEF only), 25 (MSAVI only), 16 (both).
// RNG: mulberry32(42 + site index) for state points, mulberry32(1000 + site index) for T3.

var SITES = [
  ['draa_middle', 'oasis', [-6.00, 29.90, -5.50, 30.50]], ['tafilalet', 'oasis', [-4.45, 31.15, -4.10, 31.55]],
  ['skoura', 'oasis', [-6.70, 30.98, -6.45, 31.15]], ['ferlo_sn', 'sahel', [-15.60, 15.70, -15.00, 16.20]],
  ['oudalan_bf', 'sahel', [-0.60, 14.20, 0.00, 14.60]], ['fakara_ne', 'sahel', [2.40, 13.30, 2.90, 13.70]]];

function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function shuffle(arr, rnd) { var a = arr.slice(); for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(rnd() * (i + 1));
  var t = a[i]; a[i] = a[j]; a[j] = t; } return a; }
function inZone(pts, radius) {
  var veg = pts.filter(function (p) { return [10, 30, 40].indexOf(p.wc) >= 0; });
  var lat0 = pts[0].lat * Math.PI / 180, kx = 111320 * Math.cos(lat0), ky = 110570, cell = radius, grid = {};
  veg.forEach(function (v) { var k = Math.floor(v.lon * kx / cell) + ',' + Math.floor(v.lat * ky / cell); (grid[k] = grid[k] || []).push(v); });
  return pts.filter(function (p) {
    var gx = Math.floor(p.lon * kx / cell), gy = Math.floor(p.lat * ky / cell);
    for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) {
      var L = grid[(gx + dx) + ',' + (gy + dy)] || [];
      for (var i = 0; i < L.length; i++) if (Math.hypot((p.lon - L[i].lon) * kx, (p.lat - L[i].lat) * ky) <= radius) return true;
    }
    return false;
  });
}
// Pool request (per site):
//   wc.reduceRegions({collection: ee.FeatureCollection.randomPoints({region: box, points: n, seed: 42}),
//                     reducer: ee.Reducer.first(), scale: 10})
// T3 values (per site): dcos.addBands(msavi(2023).subtract(msavi(2018)).rename('dm'))
//                     .reduceRegions({collection: t3points, reducer: ee.Reducer.first(), scale: 10, tileScale: 4})
// Selection code: see the steps above; identical logic to the session log.
