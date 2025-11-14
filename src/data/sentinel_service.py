# src/data/sentinel_service.py
import ee
import pandas as pd
import numpy as np
from datetime import datetime
from shapely.geometry import shape, mapping
from typing import Tuple, Dict, Any

# ============================================================
#               EARTH ENGINE INITIALIZATION
# ============================================================

def init_ee():
    """
    Safely initialize Google Earth Engine.
    Uses your project ID for quota.
    Falls back to interactive authentication if needed.
    """
    PROJECT_ID = "mineral-oxide-477807-b2"

    try:
        ee.Initialize(project=PROJECT_ID)
        print("✅ Earth Engine initialized with project:", PROJECT_ID)
        return
    except Exception:
        print("⚠️ EE direct init failed. Trying interactive login...")

    try:
        ee.Authenticate()
        ee.Initialize(project=PROJECT_ID)
        print("🔄 EE authenticated and initialized.")
    except Exception as e:
        print("❌ Earth Engine initialization FAILED:", e)
        print("\n➡️ Run this manually inside terminal:\n")
        print("python")
        print(">>> import ee")
        print(">>> ee.Authenticate()")
        print(">>> ee.Initialize(project='mineral-oxide-477807-b2')")
        print(">>> exit()")
        print("\n------------------------------------------------------------------")


# Initialize immediately when imported
init_ee()


# ============================================================
#                   SENTINEL-2 INDEX FUNCTIONS
# ============================================================

def add_indices(img):
    """
    Attach NDVI, EVI, NDRE, CIre, MSAVI2 to Sentinel-2 image.
    """
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")

    evi = img.expression(
        '2.5 * ((NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1))',
        {"NIR": img.select("B8"), "RED": img.select("B4"), "BLUE": img.select("B2")}
    ).rename("EVI")

    ndre = img.normalizedDifference(["B8", "B5"]).rename("NDRE")

    cire = img.expression(
        "(B7 / B5) - 1",
        {"B7": img.select("B7"), "B5": img.select("B5")}
    ).rename("CIre")

    msavi2 = img.expression(
        "(2 * NIR + 1 - sqrt((2*NIR + 1)**2 - 8*(NIR - RED))) / 2",
        {"NIR": img.select("B8"), "RED": img.select("B4")}
    ).rename("MSAVI2")

    return img.addBands([ndvi, evi, ndre, cire, msavi2])


# ============================================================
#                  5-DAY TIME-SERIES EXTRACTOR
# ============================================================

def extract_5day_ts(geojson_geom, start_date, end_date, cloud_thresh=30) -> pd.DataFrame:
    """
    Extracts NDVI/EVI/NDRE/CIre/MSAVI2 every 5 days.
    Clean time-series for charts + stage aggregation.
    """
    geom_ee = ee.Geometry(mapping(shape(geojson_geom)))

    S2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geom_ee)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_thresh))
        .map(add_indices)
    )

    # Build 5-day windows
    s = pd.to_datetime(start_date)
    e = pd.to_datetime(end_date)

    windows = []
    cur = s

    while cur <= e:
        wnd_end = min(cur + pd.Timedelta(days=4), e)
        windows.append((cur.strftime("%Y-%m-%d"), wnd_end.strftime("%Y-%m-%d")))
        cur = wnd_end + pd.Timedelta(days=1)

    rows = []

    for s2, e2 in windows:
        img = S2.filterDate(s2, e2).mean()

        try:
            stats = img.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geom_ee,
                scale=10,
                maxPixels=1e9
            ).getInfo()
        except Exception:
            stats = {}

        rows.append({
            "start_date": s2,
            "NDVI": stats.get("NDVI"),
            "EVI": stats.get("EVI"),
            "NDRE": stats.get("NDRE"),
            "CIre": stats.get("CIre"),
            "MSAVI2": stats.get("MSAVI2"),
        })

    df = pd.DataFrame(rows)

    # Convert None → NaN
    for col in ["NDVI", "EVI", "NDRE", "CIre", "MSAVI2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ============================================================
#        MAIN FUNCTION: MODEL FEATURES + NDVI TIME-SERIES
# ============================================================

def extract_veg_features_for_polygon(
    geojson_geom: dict, 
    year: int, 
    return_timeseries: bool = True
) -> Tuple[dict, Any]:
    """
    RETURNS:
      - features → SAME 7-stage aggregated features used during training
      - ndvi_ts → clean NDVI time-series for chart

    THIS DOES NOT CHANGE MODEL FEATURES
    """
    start = f"{year}-04-01"
    end = f"{year}-10-15"

    df = extract_5day_ts(geojson_geom, start, end)

    # If EVERYTHING is NaN → no data available
    if df.drop(columns="start_date").isna().all().all():
        raise ValueError("No Sentinel-2 data found in polygon for that season.")

    # Interpolate missing values
    df_interp = df.interpolate(limit_direction="both")

    # Split into 7 stages — same logic as your model training
    n = len(df_interp)
    bins = np.linspace(0, n, 8, dtype=int)

    # Build feature dictionary
    features = {}

    for col in ["NDVI", "EVI", "NDRE", "CIre", "MSAVI2"]:
        arr = df_interp[col].values

        for i in range(7):
            chunk = arr[bins[i]:bins[i+1]]
            mean_val = float(np.nanmean(chunk)) if len(chunk) else float("nan")

            features[f"{col.lower()}_smooth_stage{i+1}"] = mean_val

    # Time-series only for front-end NDVI chart
    if return_timeseries:
        ndvi_ts = {
            "dates": df_interp["start_date"].astype(str).tolist(),
            "values": [
                None if pd.isna(v) else float(v) 
                for v in df_interp["NDVI"].tolist()
            ]
        }
        return features, ndvi_ts

    return features, None
