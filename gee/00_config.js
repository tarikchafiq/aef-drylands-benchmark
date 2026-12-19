/**
 * 00_config.js — shared configuration (copy into each script or require() it
 * from your Earth Engine repository).
 *
 * AOIs are approximate bounding boxes chosen for the study design.
 * The authors must confirm or adjust them before sampling.
 */

// Reference year for the single-date tasks (T1 oasis, T2 Sahel degradation).
// It must match the date of the very-high-resolution imagery used for photo-interpretation.
exports.YEAR = 2023;

// Pair of years for the change task (T3).
exports.YEAR_T0 = 2018;
exports.YEAR_T1 = 2023;

// Study sites. task: 'oasis' (Morocco) or 'sahel' (land-degradation state).
exports.SITES = {
  // Morocco — oasis systems (T1)
  draa_middle: {task: 'oasis', geom: ee.Geometry.Rectangle([-6.00, 29.90, -5.50, 30.50])}, // Middle Draa (Zagora–Tagounite)
  tafilalet:   {task: 'oasis', geom: ee.Geometry.Rectangle([-4.45, 31.15, -4.10, 31.55])}, // Erfoud–Rissani
  skoura:      {task: 'oasis', geom: ee.Geometry.Rectangle([-6.70, 30.98, -6.45, 31.15])}, // comparable to Rayne et al. (2023)
  // Sahel — land-degradation state (T2)
  ferlo_sn:    {task: 'sahel', geom: ee.Geometry.Rectangle([-15.60, 15.70, -15.00, 16.20])}, // Ferlo, Senegal
  oudalan_bf:  {task: 'sahel', geom: ee.Geometry.Rectangle([-0.60, 14.20, 0.00, 14.60])},    // Oudalan, Burkina Faso
  fakara_ne:   {task: 'sahel', geom: ee.Geometry.Rectangle([2.40, 13.30, 2.90, 13.70])}      // Fakara, Niger
};

// Class legends (class_id -> label). Photo-interpretation keys are in docs/interpretation_key.md
exports.CLASSES = {
  oasis: {0: 'active_palm_grove', 1: 'abandoned_field', 2: 'bare_reg_sand', 3: 'built_up', 4: 'wadi_bed'},
  sahel: {0: 'degraded_bare_crusted', 1: 'herbaceous_rangeland', 2: 'woody_savanna_parkland', 3: 'cropland'}
};

// Sentinel-2 settings
exports.S2_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
exports.CS_THRESHOLD = 0.60; // Cloud Score+ cs_cdf threshold (Google recommendation range 0.50–0.65)
