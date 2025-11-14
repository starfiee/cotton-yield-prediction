# Cotton Dataset Audit Report

- File: `cotton_sentinel_with_yield_by_farmer_year.csv`
- Shape: 297 rows × 60 cols

## Columns and dtypes

field_id                 object
year                      int64
centroid_lat            float64
centroid_lon            float64
area_acres              float64
geometry                 object
CIre_smooth_stage1      float64
CIre_smooth_stage2      float64
CIre_smooth_stage3      float64
CIre_smooth_stage4      float64
CIre_smooth_stage5      float64
CIre_smooth_stage6      float64
CIre_smooth_stage7      float64
EVI_smooth_stage1       float64
EVI_smooth_stage2       float64
EVI_smooth_stage3       float64
EVI_smooth_stage4       float64
EVI_smooth_stage5       float64
EVI_smooth_stage6       float64
EVI_smooth_stage7       float64
MSAVI2_smooth_stage1    float64
MSAVI2_smooth_stage2    float64
MSAVI2_smooth_stage3    float64
MSAVI2_smooth_stage4    float64
MSAVI2_smooth_stage5    float64
MSAVI2_smooth_stage6    float64
MSAVI2_smooth_stage7    float64
NDRE_smooth_stage1      float64
NDRE_smooth_stage2      float64
NDRE_smooth_stage3      float64
NDRE_smooth_stage4      float64
NDRE_smooth_stage5      float64
NDRE_smooth_stage6      float64
NDRE_smooth_stage7      float64
NDVI_smooth_stage1      float64
NDVI_smooth_stage2      float64
NDVI_smooth_stage3      float64
NDVI_smooth_stage4      float64
NDVI_smooth_stage5      float64
NDVI_smooth_stage6      float64
NDVI_smooth_stage7      float64
NDWI_smooth_stage1      float64
NDWI_smooth_stage2      float64
NDWI_smooth_stage3      float64
NDWI_smooth_stage4      float64
NDWI_smooth_stage5      float64
NDWI_smooth_stage6      float64
NDWI_smooth_stage7      float64
tmax_mean_c             float64
tmin_mean_c             float64
tmean_mean_c            float64
dewpt_mean_c            float64
radiation_mean_w_m2     float64
pressure_mean_hpa       float64
wind_speed_mean_m_s     float64
cloud_index_mean        float64
gdd_sum_cdeg            float64
vpd_mean_kpa            float64
farmer_id               float64
yield_from_yield        float64


## Missing values (top 20)

farmer_id             78
yield_from_yield      69
NDWI_smooth_stage4     0
NDRE_smooth_stage6     0
NDRE_smooth_stage7     0
NDVI_smooth_stage1     0
NDVI_smooth_stage2     0
NDVI_smooth_stage3     0
NDVI_smooth_stage4     0
NDVI_smooth_stage5     0
NDVI_smooth_stage6     0
NDVI_smooth_stage7     0
NDWI_smooth_stage1     0
NDWI_smooth_stage2     0
NDWI_smooth_stage3     0
NDWI_smooth_stage5     0
year                   0
NDWI_smooth_stage6     0
NDWI_smooth_stage7     0
tmax_mean_c            0


## Target variable distribution (yield_from_yield)

count    228.000000
mean      16.905034
std        6.027778
min        5.000000
25%       13.000000
50%       16.000000
75%       20.000000
max       45.000000


## Duplicate rows
0 duplicates found.
