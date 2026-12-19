import os
"""Shared definitions: feature sets, spatial blocks, classifiers."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

INDICES = ["NDVI", "MSAVI", "SAVI", "NDMI", "BSI"]
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
AEF = [f"A{i:02d}" for i in range(64)]

F1 = [f"{i}_ann" for i in INDICES]
F2 = [f"{i}_{s}" for i in INDICES for s in ("p10", "p50", "p90", "stdDev")]
F3 = [f"{b}_med" for b in S2_BANDS] + F2
F4 = AEF
F5 = AEF + F2

FEATURE_SETS = {
    "F1_IDX-ANN": F1,
    "F2_IDX-TS": F2,
    "F3_S2-FULL": F3,
    "F4_AEF": F4,
    "F5_AEF+IDX": F5,
}

# Budgets (labelled samples per class) and repetitions, fixed a priori.
BUDGETS = [2, 5, 10, 20, 50]
N_REPS = 20
N_FOLDS = 5
BLOCK_KM = 25.0


def make_classifier(name: str, n_per_class: int, seed: int):
    """Fixed hyper-parameters (no tuning: inner CV is impossible at n=2-5)."""
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    if name == "knn":
        k = 1 if n_per_class < 5 else 3
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed)
    raise ValueError(name)


CLASSIFIERS = ["lr", "knn", "rf"]


def add_blocks(df: pd.DataFrame, block_km: float = BLOCK_KM, global_blocks: bool = True) -> pd.DataFrame:
    """Square spatial blocks of side block_km. With global_blocks (default), one grid
    for the whole table (equirectangular at the mean latitude), so a block is never split
    between reporting units; otherwise one grid per site."""
    out = df.copy()
    if global_blocks:
        lat0 = np.deg2rad(float(os.environ["GRID_LAT0"]) if os.environ.get("GRID_LAT0") else out["lat"].mean())
        bx = np.floor(out["lon"].to_numpy() * 111.32 * np.cos(lat0) / block_km).astype(int)
        by = np.floor(out["lat"].to_numpy() * 110.57 / block_km).astype(int)
        out["block"] = [f"b_{a}_{b}" for a, b in zip(bx, by)]
        return out
    ids = []
    for site, g in out.groupby("site"):
        lat0 = np.deg2rad(g["lat"].mean())
        x = g["lon"].to_numpy() * 111.32 * np.cos(lat0)
        y = g["lat"].to_numpy() * 110.57
        bx = np.floor(x / block_km).astype(int)
        by = np.floor(y / block_km).astype(int)
        ids.append(pd.Series([f"{site}_{a}_{b}" for a, b in zip(bx, by)], index=g.index))
    out["block"] = pd.concat(ids)
    return out


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int, global_blocks: bool = True) -> pd.Series:
    """Random assignment of whole blocks to folds (globally, or within each site)."""
    rng = np.random.default_rng(seed)
    fold = pd.Series(-1, index=df.index)
    if global_blocks and os.environ.get("GRID_FOLDMAP") and seed == 2026:
        # shared fold assignment of v6 (blocks of the five-class + binary table, seed 2026)
        fm = pd.read_csv(os.environ["GRID_FOLDMAP"]).set_index("block")["fold"]
        return df["block"].map(fm).astype(int)
    if global_blocks:
        blocks = np.array(sorted(df["block"].unique()), dtype=object)
        rng.shuffle(blocks)
        mapping = {b: i % n_folds for i, b in enumerate(blocks)}
        return df["block"].map(mapping)
    for site, g in df.groupby("site"):
        blocks = np.array(sorted(g["block"].unique()), dtype=object)
        rng.shuffle(blocks)
        mapping = {b: i % n_folds for i, b in enumerate(blocks)}
        fold.loc[g.index] = g["block"].map(mapping)
    return fold


def sample_per_class(df: pd.DataFrame, n: int, rng) -> pd.DataFrame | None:
    """Draw n points per class without replacement; None if a class has < n points."""
    parts = []
    for c, g in df.groupby("class_id"):
        if len(g) < n:
            return None
        parts.append(g.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1))))
    return pd.concat(parts)
