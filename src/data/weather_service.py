# src/data/weather_service.py
import requests
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import time

POWER_BASE = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_VARS = [
    "PRECTOT","T2M_MAX","T2M_MIN","T2M","T2MDEW",
    "RH2M","ALLSKY_SFC_SW_DWN","WS10M","PS","ALLSKY_KT"
]

def nasa_power_request(lat, lon, start_date, end_date, timeout=30):
    """Return daily dataframe from NASA POWER (ag community)."""
    params = {
        "start": start_date.replace("-", ""),
        "end": end_date.replace("-", ""),
        "latitude": float(lat),
        "longitude": float(lon),
        "parameters": ",".join(POWER_VARS),
        "community": "ag",
        "format": "JSON",
        "user": "cottonproj"
    }
    resp = requests.get(POWER_BASE, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    prop = data.get("properties", {})
    param_data = prop.get("parameter", {})
    if not param_data:
        return pd.DataFrame(columns=["date"] + POWER_VARS)
    any_var = next(iter(param_data))
    dates = sorted(param_data[any_var].keys())
    rows = []
    for d in dates:
        row = {"date": datetime.strptime(d, "%Y%m%d").date()}
        for v in POWER_VARS:
            row[v] = param_data.get(v, {}).get(d, np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    for v in POWER_VARS:
        df[v] = pd.to_numeric(df[v], errors="coerce")
    return df

def compute_vpd(tmean, rh):
    if pd.isna(tmean) or pd.isna(rh):
        return np.nan
    es = 0.6108 * np.exp(17.27 * tmean / (tmean + 237.3))
    ea = es * (rh / 100.0)
    return float(es - ea)

def compute_gdd_series(tmax_series, tmin_series, base=15.0):
    tmax = np.array(tmax_series, dtype=float)
    tmin = np.array(tmin_series, dtype=float)
    tmean = (tmax + tmin) / 2.0
    gdd = np.maximum(0.0, tmean - base)
    return gdd

def get_seasonal_weather_for_point(lat, lon, year, start_month_day="04-01", end_month_day="10-15"):
    """Return dict of aggregated features matching model input."""
    start = f"{year}-{start_month_day}"
    end = f"{year}-{end_month_day}"
    try:
        df_daily = nasa_power_request(lat, lon, start, end, timeout=30)
    except Exception as e:
        # return empty dict on failure, caller can handle fallback
        return {}

    # Ensure columns present
    for v in POWER_VARS:
        if v not in df_daily.columns:
            df_daily[v] = np.nan
        df_daily[v] = pd.to_numeric(df_daily[v], errors="coerce")
    out = {}
    out["precip_sum_mm"] = float(df_daily["PRECTOT"].sum(skipna=True))
    out["tmax_mean_c"] = float(df_daily["T2M_MAX"].mean(skipna=True))
    out["tmin_mean_c"] = float(df_daily["T2M_MIN"].mean(skipna=True))
    out["tmean_mean_c"] = float(df_daily["T2M"].mean(skipna=True))
    out["dewpt_mean_c"] = float(df_daily["T2MDEW"].mean(skipna=True))
    out["radiation_mean_w_m2"] = float(df_daily["ALLSKY_SFC_SW_DWN"].mean(skipna=True))
    out["pressure_mean_hpa"] = float(df_daily["PS"].mean(skipna=True))
    out["wind_speed_mean_m_s"] = float(df_daily["WS10M"].mean(skipna=True))
    out["cloud_index_mean"] = float(df_daily["ALLSKY_KT"].mean(skipna=True))
    # GDD & VPD
    gdd_series = compute_gdd_series(df_daily["T2M_MAX"].fillna(np.nan), df_daily["T2M_MIN"].fillna(np.nan))
    out["gdd_sum_cdeg"] = float(np.nansum(gdd_series))
    out["vpd_mean_kpa"] = float(compute_vpd(df_daily["T2M"].mean(skipna=True), df_daily["RH2M"].mean(skipna=True)))
    # also return the raw df if user wants more diagnostics
    out["_df_daily_rows"] = len(df_daily)
    return out
