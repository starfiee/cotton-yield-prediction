# src/features/feature_engineering.py
import numpy as np
import pandas as pd

# final_features list you used in training (copied from your run)
FINAL_FEATURES = [
 'EVI_smooth_stage5','evi_slope','ndre_peak_stage','ndre_cv','evi_min',
 'cire_peak_stage','cire_veg_peak_ratio','CIre_smooth_stage6','EVI_smooth_stage3',
 'cire_cv','temp_range','cire_early_peak_ratio','CIre_smooth_stage3',
 'evi_early_peak_ratio','EVI_smooth_stage7','ndwi_late_peak_ratio','evi_mean',
 'msavi2_slope','radiation_mean_w_m2','MSAVI2_smooth_stage7','CIre_smooth_stage7',
 'evi_mid_growth','evi_veg_peak_ratio','radiation_temp_ratio','thermal_efficiency',
 'msavi2_early_growth','EVI_smooth_stage6','ndwi_peak_stage','cire_min','area_acres',
 'ndwi_early_peak_ratio','gdd_vpd_ratio','msavi2_senescence','cire_mid_growth',
 'ndvi_amplitude','ndwi_veg_peak_ratio','evi_amplitude','EVI_smooth_stage1',
 'evi_cv','cloud_index_mean','cire_senescence','evap_demand','cire_peak_value',
 'CIre_smooth_stage4','EVI_smooth_stage4','CIre_smooth_stage5','evi_peak_value',
 'MSAVI2_smooth_stage6','evi_early_growth'
]

def _split_into_stages(df_vi, n_stages=7):
    """df_vi: DataFrame each row is one 5-day window with columns: start_date,end_date,NDVI,EVI,... 
       Return arrays of stage-wise means for each VI as dict: {vi: [stage1_mean,...,stage7_mean]}"""
    # assume df_vi is ordered by date
    n = len(df_vi)
    if n == 0:
        # return NaNs
        return {col: [np.nan]*n_stages for col in ['NDVI','EVI','NDWI','NDRE','CIre','MSAVI2']}
    # compute roughly equal bins by index
    bins = np.array_split(np.arange(n), n_stages)
    out = {}
    vis = ['NDVI','EVI','NDWI','NDRE','CIre','MSAVI2']
    for vi in vis:
        vals = []
        for b in bins:
            if len(b)==0:
                vals.append(np.nan)
            else:
                vals.append(df_vi.iloc[b][vi].mean())
        out[vi] = vals
    return out

def compute_stage_features(df_vi, area_acres=None, weather_aggs=None):
    """
    df_vi: DataFrame ordered by date with columns NDVI,EVI,NDWI,NDRE,CIre,MSAVI2
    weather_aggs: dict returned from weather_service.aggregate_seasonal_features
    returns: dict of features (matching FINAL_FEATURES keys where possible)
    """
    stage = _split_into_stages(df_vi, n_stages=7)
    feat = {}
    # add simple stage means as EVI_smooth_stageX etc.
    for i in range(1,8):
        feat[f"EVI_smooth_stage{i}"] = stage['EVI'][i-1]
        feat[f"NDVI_smooth_stage{i}"] = stage['NDVI'][i-1]
        feat[f"NDWI_smooth_stage{i}"] = stage['NDWI'][i-1]
        feat[f"NDRE_smooth_stage{i}"] = stage['NDRE'][i-1]
        feat[f"MSAVI2_smooth_stage{i}"] = stage['MSAVI2'][i-1]
        feat[f"CIre_smooth_stage{i}"] = stage['CIre'][i-1]
    # derived features (approx.)
    def amplitude(arr):
        arr = np.array(arr, dtype=float)
        if np.all(np.isnan(arr)): return np.nan
        return np.nanmax(arr) - np.nanmin(arr)
    def cv(arr):
        arr = np.array(arr, dtype=float)
        if np.nanmean(arr)==0: return np.nan
        return np.nanstd(arr)/np.nanmean(arr)
    # evi derived
    feat['evi_mean'] = np.nanmean(stage['EVI'])
    feat['evi_slope'] = np.nan if len(stage['EVI'])<2 else np.polyfit(np.arange(7), np.array(stage['EVI'], dtype=float), 1)[0]
    feat['evi_amplitude'] = amplitude(stage['EVI'])
    feat['evi_cv'] = cv(stage['EVI'])
    feat['evi_min'] = np.nanmin(stage['EVI'])
    feat['evi_peak_value'] = np.nanmax(stage['EVI'])
    feat['evi_peak_stage'] = int(np.nanargmax(stage['EVI']))+1 if not np.all(np.isnan(stage['EVI'])) else np.nan
    # ndre derived
    feat['ndre_cv'] = cv(stage['NDRE'])
    feat['ndre_peak_stage'] = int(np.nanargmax(stage['NDRE']))+1 if not np.all(np.isnan(stage['NDRE'])) else np.nan
    feat['ndre_veg_peak_ratio'] = (np.nanmax(stage['NDRE'])/np.nanmean(stage['NDRE'])) if np.nanmean(stage['NDRE']) else np.nan
    # ndwi derived
    feat['ndwi_peak_stage'] = int(np.nanargmax(stage['NDWI']))+1 if not np.all(np.isnan(stage['NDWI'])) else np.nan
    feat['ndwi_veg_peak_ratio'] = (np.nanmax(stage['NDWI'])/np.nanmean(stage['NDWI'])) if np.nanmean(stage['NDWI']) else np.nan
    feat['ndwi_early_peak_ratio'] = (stage['NDWI'][1]/(np.nanmax(stage['NDWI'])+1e-6)) if len(stage['NDWI'])>1 else np.nan
    feat['ndwi_late_peak_ratio'] = (stage['NDWI'][-2]/(np.nanmax(stage['NDWI'])+1e-6)) if len(stage['NDWI'])>1 else np.nan
    # cire derived
    feat['cire_cv'] = cv(stage['CIre'])
    feat['cire_min'] = np.nanmin(stage['CIre'])
    feat['cire_peak_stage'] = int(np.nanargmax(stage['CIre']))+1 if not np.all(np.isnan(stage['CIre'])) else np.nan
    feat['cire_peak_value'] = np.nanmax(stage['CIre'])
    feat['cire_mid_growth'] = stage['CIre'][3]
    # msavi2 derived
    feat['msavi2_slope'] = np.nan if len(stage['MSAVI2'])<2 else np.polyfit(np.arange(7), np.array(stage['MSAVI2'], dtype=float), 1)[0]
    feat['msavi2_early_growth'] = stage['MSAVI2'][1]
    feat['msavi2_senescence'] = stage['MSAVI2'][-2]
    # agricultural combos
    if weather_aggs:
        feat.update({
            "radiation_mean_w_m2": weather_aggs.get("radiation_mean_w_m2"),
            "cloud_index_mean": weather_aggs.get("cloud_index_mean"),
            "tmax_mean_c": weather_aggs.get("tmax_mean_c"),
            "tmin_mean_c": weather_aggs.get("tmin_mean_c"),
            "tmean_mean_c": weather_aggs.get("tmean_mean_c"),
            "dewpt_mean_c": weather_aggs.get("dewpt_mean_c"),
            "gdd_sum_cdeg": weather_aggs.get("gdd_sum_cdeg"),
            "vpd_mean_kpa": weather_aggs.get("vpd_mean_kpa"),
        })
        # combos used in your feature set:
        if weather_aggs.get("vpd_mean_kpa") and weather_aggs.get("gdd_sum_cdeg"):
            feat['gdd_vpd_ratio'] = weather_aggs.get("gdd_sum_cdeg") / (weather_aggs.get("vpd_mean_kpa") + 1e-6)
        else:
            feat['gdd_vpd_ratio'] = np.nan
        # radiation_temp_ratio, evap_demand, thermal_efficiency approximations
        feat['radiation_temp_ratio'] = weather_aggs.get("radiation_mean_w_m2") / (weather_aggs.get("tmean_mean_c") + 273.15) if weather_aggs.get("tmean_mean_c") else np.nan
        feat['thermal_efficiency'] = (feat['evi_mean'] / (weather_aggs.get("tmean_mean_c") + 1e-6)) if weather_aggs.get("tmean_mean_c") else np.nan
        feat['evap_demand'] = (weather_aggs.get("tmax_mean_c") - weather_aggs.get("dewpt_mean_c")) if weather_aggs.get("tmax_mean_c") and weather_aggs.get("dewpt_mean_c") else np.nan
        feat['temp_range'] = weather_aggs.get("tmax_mean_c") - weather_aggs.get("tmin_mean_c") if weather_aggs.get("tmax_mean_c") and weather_aggs.get("tmin_mean_c") else np.nan
    # area
    feat['area_acres'] = area_acres
    return feat
