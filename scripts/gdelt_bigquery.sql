-- Lean BigQuery Sandbox version (drops heavy V2Themes & V2Locations columns).
-- Check the top-right green badge BEFORE clicking Run — stay well under 1 TB/month free tier!
-- If 2023-04-01..2026-12-20 is ~400-500 GB, you still have quota left for 2019-10-01..2023-03-31 if desired.
-- Export result as CSV -> save to: data/raw/gdelt_headlines.csv

SELECT
  PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING)) AS pub_ts,
  DocumentIdentifier AS url,
  REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS headline,
  V2Tone AS tone_raw
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE DATE(_PARTITIONTIME) BETWEEN '2023-04-01' AND '2026-12-20'
  AND Extras LIKE '%<PAGE_TITLE>%'
  AND REGEXP_CONTAINS(
    Extras,
    r'(?i)(Bab el-Mandeb|Red Sea|Houthi|Suez Canal|Panama Canal|Strait of Hormuz|Malacca Strait|shipping lane|chokepoint|container ship)'
  )
LIMIT 50000;
