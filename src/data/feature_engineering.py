# src/data/feature_engineering.py
import pandas as pd
import numpy as np
from typing import List, Dict

def safe_diff(series):
    if len(series) < 2:
        return np.nan
    return series.iloc[-1] - series.iloc[0]

def extract_time_features(vi_df: pd.DataFrame) -> Dict:
    """
    Input vi_df: rows per 5-day period with columns NDVI, EVI, NDWI, NDRE, CIre, MSAVI2
    Output: dictionary of derived features (means, slopes, amplitude, peaks, cv, etc.)
    NOTE: This must match the transformations used during training.
    """
    out = {}
    for col in ["NDVI","EVI","NDWI","NDRE","CIre","MSAVI2"]:
        if col not in vi_df.columns:
            out.update({
                f"{col.lower()}_mean": np.nan,
                f"{col.lower()}_std": np.nan,
                f"{col.lower()}_min": np.nan,
                f"{col.lower()}_max": np.nan,
                f"{col.lower()}_cv": np.nan,
                f"{col.lower()}_slope": np.nan,
            })
            continue
        s = vi_df[col].astype(float)
        out[f"{col.lower()}_mean"] = float(s.mean()) if not s.dropna().empty else np.nan
        out[f"{col.lower()}_std"] = float(s.std()) if not s.dropna().empty else np.nan
        out[f"{col.lower()}_min"] = float(s.min()) if not s.dropna().empty else np.nan
        out[f"{col.lower()}_max"] = float(s.max()) if not s.dropna().empty else np.nan
        out[f"{col.lower()}_cv"] = float(s.std() / s.mean()) if (s.mean() not in (0, np.nan) and not s.dropna().empty) else np.nan
        # slope = last - first (approx)
        try:
            slope_val = np.nan
            s_nonnull = s.dropna()
            if len(s_nonnull) >= 2:
                slope_val = float(s_nonnull.iloc[-1] - s_nonnull.iloc[0])
            out[f"{col.lower()}_slope"] = slope_val
        except Exception:
            out[f"{col.lower()}_slope"] = np.nan
    return out

def assemble_features(vi_df: pd.DataFrame, weather_features: Dict, meta: Dict = None) -> pd.Series:
    """
    Produce a single-row Series with the exact final features the model expects.
    meta can include area_acres, year, centroid, etc.
    """
    derived = extract_time_features(vi_df)
    row = {}
    # basic meta
    if meta is None:
        meta = {}
    row.update(meta)
    # add weather features
    row.update(weather_features)
    # add vegetation-derived features
    row.update(derived)

    # Now keep only features in the final feature list (we'll filter later)
    return pd.Series(row)

def load_feature_list(path: str) -> List[str]:
    with open(path, "r") as f:
        cols = [l.strip() for l in f.readlines() if l.strip()]
    return cols

def select_final_features(feature_series: pd.Series, feature_list: List[str]) -> pd.Series:
    """
    Ensure ordering and presence of final features. Missing features -> NaN
    """
    out = {}
    for f in feature_list:
        out[f] = float(feature_series.get(f, np.nan)) if pd.notna(feature_series.get(f, np.nan)) else np.nan
    return pd.Series(out)
