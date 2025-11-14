# src/data/pipeline.py
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple

# local services
from src.data.sentinel_service import extract_veg_features_for_polygon
from src.data.weather_service import get_seasonal_weather_for_point

ROOT = Path("D:/Cotton Updated Project")
MODEL_PATH = ROOT / "src" / "models" / "cotton_rf_model.pkl"
FEATURE_ORDER_PATH = ROOT / "data" / "processed" / "feature_engineering" / "feature_order.txt"

# load model (raise helpful error if missing)
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

def load_feature_order():
    if not FEATURE_ORDER_PATH.exists():
        raise FileNotFoundError(f"Feature order file not found: {FEATURE_ORDER_PATH}")
    lines = FEATURE_ORDER_PATH.read_text().splitlines()
    return [l.strip() for l in lines if l.strip()]

FEATURE_ORDER = load_feature_order()

def make_feature_vector(veg_feats: Dict[str, Any], weather_feats: Dict[str, Any]) -> Tuple[list, Dict[str, Any]]:
    """
    Merge veg + weather features -> ordered vector according to FEATURE_ORDER.
    Returns (vector, merged_feature_dict)
    """
    merged = {}
    merged.update(veg_feats or {})
    merged.update(weather_feats or {})

    vec = []
    for k in FEATURE_ORDER:
        v = merged.get(k, np.nan)
        # convert numpy types to python float if necessary
        if isinstance(v, (np.floating, np.integer)):
            v = float(v)
        vec.append(v)
    return vec, merged

def sanitize_vector_for_model(vec):
    """
    Replace NaN with median or 0 so model doesn't get inf/nan.
    (Prefer median replacement could be improved if you stored training medians.)
    """
    arr = np.array(vec, dtype=float)
    # replace NaN with column-wise 0 (simple fallback). If you have training medians, load them here.
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        # replace with 0
        arr[nan_mask] = 0.0
    return arr.tolist()

def run_prediction_for_polygon(geojson_polygon: dict, year: int) -> Dict[str, Any]:
    """
    Orchestrator called by webapp:
      - extract veg features (7-stage)
      - get seasonal weather features for polygon centroid
      - build ordered feature vector
      - run model.predict and return structured JSON-friendly result
    """
    # 1) vegetation features + timeseries
    veg_feats, veg_ts = extract_veg_features_for_polygon(geojson_polygon, year, return_timeseries=True)

    # 2) weather features: use centroid to get weather
    try:
        coords = geojson_polygon.get("coordinates", [[]])[0]
        lon = float(np.mean([p[0] for p in coords]))
        lat = float(np.mean([p[1] for p in coords]))
    except Exception:
        # fallback: if geometry is something else
        lat, lon = None, None

    weather_feats = {}
    try:
        if lat is not None and lon is not None:
            weather_feats = get_seasonal_weather_for_point(lat, lon, year)
        else:
            weather_feats = {}
    except Exception:
        # weather fetch failure -> continue, model might still run (but with default / zeros)
        weather_feats = {}

    # 3) create feature vector matching FEATURE_ORDER
    vec, merged = make_feature_vector(veg_feats, weather_feats)
    vec = sanitize_vector_for_model(vec)

    # 4) predict
    pred = model.predict([vec])[0]

    # 5) prepare result (force python types, avoid NaN)
    def clean_val(v):
        if v is None:
            return None
        try:
            if isinstance(v, (np.floating, np.integer)):
                v = float(v)
            if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                return None
            return v
        except Exception:
            return None

    result = {
        "yield_prediction": clean_val(pred),
        "veg_features": {k: clean_val(v) for k, v in veg_feats.items()},
        "veg_ts": veg_ts,  # veg_ts uses None for missing values
        "weather_features": {k: clean_val(v) for k, v in weather_feats.items()},
        "feature_vector": [clean_val(x) for x in vec],
        "feature_names": FEATURE_ORDER
    }

    return result
