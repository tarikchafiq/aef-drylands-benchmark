# AlphaEarth embeddings versus Sentinel-2 features for dryland land-cover mapping

Code, extracted features and raw results for the article:

> CHAFIQ, T. *et al.* (in preparation). Label efficiency and cross-zone transfer of AlphaEarth satellite embeddings versus spectral indices for land-cover mapping in African drylands. Submitted to *Remote Sensing of Environment*.

The study compares AlphaEarth Satellite Embedding V1 (2018) with Sentinel-2 index-based, band-based and multi-sensor feature sets for few-label classification (2 to 50 labels per class) of GLanCE reference units in drylands, with spatial-block cross-validation, transfer across aridity zones and longitude sectors, and a pre-registered confirmatory replication in southern Africa.

**Pre-registration of the replication:** https://osf.io/m4r5y (registered 18 December 2026). The protocol and its SHA-256 hash are in `confirm/`.

## Contents

| Folder | Content |
|---|---|
| `gee/` | Google Earth Engine scripts (JavaScript). 00–07: candidate units, features and controls for North Africa and the Sahel; 08: version properties of the AlphaEarth tiles; 09: extraction for the southern African replication; 10: aridity map for Fig. 1b. |
| `analysis/` | Python code of the main study: learning curves, refit-based inference, transfer, buffers, robustness checks, tables and figures. `common.py` holds the shared design (feature sets, budgets, blocks, classifiers). |
| `confirm/` | Pre-registered protocol (`protocol_preregistered.md`, `.sha256`), run and analysis scripts of the replication, and a sensitivity analysis that was not pre-registered (`confirm_sensitivity_n50.py`). |
| `data/` | Extracted feature tables (CSV), one row per GLanCE unit, identified by `Glance_ID`. `analysis_table_v4.csv` is the main analysis table; `confirm_southern_africa_2018.csv` is the replication table. |
| `results/` | Raw runs and summary tables. The manuscript uses `v7`, `v7r3` and `v7r4` (main study, shared fold assignment), `v6` (ten fold assignments, extra baselines) and `confirm` (replication). Earlier folders are kept for traceability. |
| `figures/` | Figures of the manuscript. |

Saved per-unit predictions (needed only to re-run the bootstrap inference without refitting) are attached to the GitHub release as `predictions_v6.zip`, `predictions_v7.zip` and `predictions_confirm.zip`. Unzip them into `results/v6/`, `results/v7/` and `results/confirm/`.

## Reproducing the analyses

Python 3.11 or later:

```bash
pip install -r requirements.txt
cd analysis
export OMP_NUM_THREADS=1 PYTHONPATH=$PWD
python review_v6.py cv 2026 2027 2028 2029 2030 2031 2032 2033 2034 2035   # ten fold assignments
python review_v6.py extra 2026 2027 2028 2029 2030 2031 2032 2033 2034 2035 # Level-1C and texture baselines
python analyse_v6.py a b c e       # refit-based inference over the ten assignments
python review_v7.py buffer          # spatial buffers, ten assignments
python review_v7.py adapt          # transfer with target-zone labels
python analyse_v7.py buffer adapt
python buffer_cells_v7.py         # buffers on common cells, 100 km super-blocks
python transfer_seeds_v7.py       # zone transfer over ten seeds (after: python review_v7.py transfer_seeds 8 9 10 11 12 13 14 15 16)
cd ../confirm
python confirm_run.py 2026 2027 2028 2029 2030 2031 2032 2033 2034 2035
python confirm_analyse.py          # applies the pre-registered decision rule; writes results/confirm/verdict.json
```

The Earth Engine scripts reproduce the feature tables from public collections (GLanCE V1, AlphaEarth Satellite Embedding V1, Sentinel-2 L1C and L2A, Cloud Score+, Sentinel-1, SRTM, Global Aridity Index). The AlphaEarth tiles of 2018 used here carry MODEL_VERSION 2.1, DATASET_VERSION 1.0 and PROCESSING_SOFTWARE_VERSION 1.01; features were extracted in December 2026.

## Data sources and licences

- **Code:** MIT licence (`LICENSE`).
- **Derived data and results in this repository:** CC BY 4.0 (`LICENSE-DATA`).
- **GLanCE training data:** Stanimirova *et al.* (2023), *Scientific Data* 10, 879, https://doi.org/10.1038/s41597-023-02798-5; dataset https://doi.org/10.34911/rdnt.x4xfh3, CC BY 4.0.
- **AlphaEarth Foundations Satellite Embedding dataset:** produced by Google and Google DeepMind, CC BY 4.0.
- Sentinel-1 and Sentinel-2 data: Copernicus, free and open access.

## Citation

Archived release: https://doi.org/10.5281/zenodo.25421303 (v1.0). See `CITATION.cff`, or the "Cite this repository" button on GitHub.
