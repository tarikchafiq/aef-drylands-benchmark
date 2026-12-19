# Pre-registered confirmatory replication: AlphaEarth embeddings vs Sentinel-2 features in the drylands of southern Africa

Written and frozen on 18 December 2026, before any feature was extracted for the new region and before any unit of the new region was labelled with features or scored. Only the number of reference units per class may be inspected before extraction (step 2). Any deviation is reported as such in the paper.

## 1. Question and hypotheses

Confirm, on new units, the result of the main study (North Africa and Sahel): with few labels, AlphaEarth Satellite Embedding V1 (F4) gives higher balanced accuracy than the strongest index-based Sentinel-2 set.

- **H1-C5 (primary, confirmatory):** five classes (barren, herbaceous, shrub, trees, built-up).
- **H1-C4 (primary, confirmatory):** four classes (the same without built-up).
- Secondary, not confirmatory: F4 versus the multi-sensor stack F6; barren versus vegetated; results by aridity zone.

## 2. Data

- **Region:** mainland Africa south of 15° S with an aridity index below 0.65 (Zomer et al., 2022). Madagascar is excluded.
- **Reference units:** GLanCE, dataset codes 1 and 2, segments extending to 2018, level-1 classes recoded exactly as in the main study. Water is excluded; ice/snow is excluded. Western Sahara rule not applicable.
- **Features (2018):** the scripts of the main study, unchanged except for the region:
  - F1, F2, F3 (Level-2A indices and bands);
  - F4 (AlphaEarth, GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL, 2018);
  - F6 (multi-sensor stack, Level-2A).
  - If extraction allows, F3-L1C and F6-L1C as secondary controls.
- **Aridity zones:** as in the main study (hyperarid < 0.03, arid 0.03–0.2, semi-arid + dry sub-humid 0.2–0.65).

## 3. Design (identical to the main study)

- 25 km square blocks, five folds; ten assignments of blocks to folds (seeds 2026–2035).
- Balanced training draws of 2, 5, 10, 20 and 50 labels per class, 20 repetitions; identical draws for every feature set.
- Classifiers: logistic regression and k-nearest neighbours, settings of the main study. Random forest is not run.
- Primary score: whole-fold balanced accuracy.
- **Budget rule:** a budget is analysed only if every training fold of the first assignment holds at least that many units of every class; budgets that fail are dropped and reported. Fixed before any score is seen.
- **Minimum size:** if a class of the five-class task has fewer than 40 units in the region, the region is enlarged once to mainland Africa south of 10° S (same aridity rule), on the counts alone, before extraction. If it still has fewer than 40, that task is not run and this is reported.

## 4. Primary test and decision rule

- **Contrast:** F4 minus the strongest index-based set (F2 or F3, whichever has the higher mean balanced accuracy for that task, budget and classifier).
- **Inference:** refit-based, as in the main study: mean over ten assignments; 95% interval and two-sided *p* from a bootstrap over 25 km blocks, assignments and repetitions (2,000 replicates); Holm adjustment across the analysed budgets within each task × classifier.
- **H1 is confirmed for a task if** the difference is positive with Holm-adjusted *p* < 0.05 at 10 and at 20 labels per class (and at 50 if that budget is analysed), **for both classifiers**.
- **H1 is partly confirmed** if this holds for one classifier only, and **not confirmed** otherwise.
- The verdict for each task is reported as it comes out, whatever it is.

## 5. What will not be done

- No change of features, classifiers, budgets, blocks or decision rule after features are extracted.
- No exclusion of units after extraction, except units with no valid AlphaEarth or Sentinel-2 value, counted and reported.
- No second region if the result is unfavourable.

## 6. Integrity

This file is copied, with its SHA-256 hash, to the authors' folder before extraction. The authors are invited to deposit it on OSF before the results are seen.
