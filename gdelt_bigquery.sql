-- Run this ONCE in the free Google BigQuery Sandbox UI (https://console.cloud.google.com/bigquery)
-- Filters strictly on _PARTITIONTIME and V2Locations/V2Themes to stay well inside the 1 TB/month free tier.
-- Export result as CSV -> save to: data/raw/gdelt_headlines.csv
-- Then run: python -m src.risk.extract_news && python -m src.risk.train_risk_model

SELECT
  PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) AS pub_ts,
  DocumentIdentifier AS url,
  REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS headline,
  V2Tone AS tone_raw,
  V2Locations AS locations_raw,
  V2Themes AS themes_raw
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE DATE(_PARTITIONTIME) BETWEEN '2019-10-01' AND '2026-12-20'
  AND Extras LIKE '%<PAGE_TITLE>%'
  AND (
    REGEXP_CONTAINS(Extras, r'(?i)(Bab el-Mandeb|Red Sea|Houthi|Suez Canal|Panama Canal|Strait of Hormuz|Malacca Strait|shipping lane|chokepoint|container ship)')
  )
  AND (
    V2Themes LIKE '%ECON_TRADE%'
    OR V2Themes LIKE '%MARITIME%'
    OR V2Themes LIKE '%SHIPPING%'
    OR V2Themes LIKE '%MILITARY%'
    OR V2Themes LIKE '%DROUGHT%'
  )
LIMIT 50000;
