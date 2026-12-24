"""Day 1-2 live data download & accessibility verification script.

Downloads and inspects:
  1. IMF PortWatch daily chokepoint transits (ArcGIS FeatureServer, HDX CSV fallback)
  2. NY Fed Global Supply Chain Pressure Index (GSCPI Excel)
  3. NASA C-MAPSS FD001 (train, test, RUL from public GitHub mirror)
  4. One gentle GDELT DOC 2.0 smoke test + BigQuery environment check

Run from repo root:
    python scripts/check_and_fetch_data.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path("data/raw")
TIMEOUT = 60
HEADERS = {"User-Agent": "explo-sc-resilience-research/0.1"}

GSCPI_URL = (
    "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"
)
PORTWATCH_ARCGIS_LAYER = (
    "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
    "Daily_Chokepoints_Data/FeatureServer/0/query"
)
HDX_PORTWATCH_META = (
    "https://data.humdata.org/api/3/action/package_show?"
    "id=91d28bb8-986d-430c-961c-6a24ecbd66ee"
)
CMAPSS_BASE = (
    "https://raw.githubusercontent.com/mapr-demos/predictive-maintenance/master/"
    "notebooks/jupyter/Dataset/CMAPSSData"
)
CMAPSS_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
    resp.raise_for_status()
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            if chunk:
                f.write(chunk)
    return dest


def fetch_gscpi() -> str:
    print("\n=== [1/4] NY Fed GSCPI ===")
    dest = RAW_DIR / "gscpi_data.xlsx"
    if not dest.exists():
        download_file(GSCPI_URL, dest)
    # NY Fed serves legacy BIFF .xls bytes under an .xlsx URL — detect magic bytes cleanly
    magic = dest.read_bytes()[:4]
    engine = "xlrd" if magic == b"\xd0\xcf\x11\xe0" else "openpyxl"
    xls = pd.ExcelFile(dest, engine=engine)
    sheet = "GSCPI Monthly Data" if "GSCPI Monthly Data" in xls.sheet_names else xls.sheet_names[0]
    raw = pd.read_excel(dest, sheet_name=sheet, header=None, engine=engine)
    header_idx = None
    for i in range(min(15, len(raw))):
        row_vals = [str(v).strip().upper() for v in raw.iloc[i].tolist()]
        if "GSCPI" in row_vals and any("DATE" in v for v in row_vals):
            header_idx = i
            break
    df = pd.read_excel(
        dest, sheet_name=sheet, header=header_idx if header_idx is not None else 0, engine=engine
    )
    df = df.dropna(how="all").iloc[:, :2]
    df.columns = ["date", "gscpi"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["gscpi"] = pd.to_numeric(df["gscpi"], errors="coerce")
    df = df.dropna(subset=["date", "gscpi"]).sort_values("date").reset_index(drop=True)
    csv_out = RAW_DIR / "gscpi_monthly.csv"
    df.to_csv(csv_out, index=False)
    print(f"OK | engine={engine} | sheets={xls.sheet_names} | used='{sheet}' | rows={len(df)} | "
          f"range={df['date'].min().date()}..{df['date'].max().date()} | "
          f"last={df.iloc[-1]['date'].date()} ({df.iloc[-1]['gscpi']:.2f})")
    return "OK"


def fetch_portwatch_arcgis(dest: Path) -> pd.DataFrame:
    """Paginate IMF PortWatch ArcGIS FeatureServer into a single DataFrame."""
    count_resp = requests.get(
        PORTWATCH_ARCGIS_LAYER,
        params={"where": "1=1", "returnCountOnly": "true", "f": "json"},
        headers=HEADERS,
        timeout=TIMEOUT,
    )
    count_resp.raise_for_status()
    total = count_resp.json().get("count", 0)
    if total == 0:
        raise RuntimeError(f"ArcGIS returned count=0: {count_resp.text[:300]}")
    print(f"PortWatch ArcGIS total rows reported: {total}")

    page_size = 2000
    rows: list[dict] = []
    offset = 0
    while offset < total:
        r = requests.get(
            PORTWATCH_ARCGIS_LAYER,
            params={
                "where": "1=1",
                "outFields": "*",
                "orderByFields": "ObjectId ASC",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "f": "json",
            },
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        feats = r.json().get("features", [])
        if not feats:
            break
        rows.extend(ft["attributes"] for ft in feats)
        offset += len(feats)
    df = pd.DataFrame(rows)
    df.to_csv(dest, index=False)
    return df


def fetch_portwatch_hdx(dest: Path) -> pd.DataFrame:
    r = requests.get(HDX_PORTWATCH_META, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    resources = r.json()["result"]["resources"]
    csv_res = next(res for res in resources if str(res.get("format", "")).upper() == "CSV")
    download_file(csv_res["url"], dest)
    return pd.read_csv(dest)


def fetch_portwatch() -> str:
    print("\n=== [2/4] IMF PortWatch Daily Chokepoints ===")
    dest = RAW_DIR / "portwatch_chokepoints_daily.csv"
    if dest.exists():
        df = pd.read_csv(dest)
    else:
        try:
            df = fetch_portwatch_arcgis(dest)
            source = "ArcGIS REST"
        except Exception as exc:
            print(f"ArcGIS failed ({exc}); trying HDX CSV fallback...")
            df = fetch_portwatch_hdx(dest)
            source = "HDX CSV"
        print(f"Downloaded via {source} -> {dest}")

    # Normalize date column cleanly
    date_col = next((c for c in ("ymd", "date", "DAY") if c in df.columns), None)
    if date_col == "date" and pd.api.types.is_numeric_dtype(df["date"]):
        df["parsed_date"] = pd.to_datetime(df["date"], unit="ms", utc=True).dt.tz_convert(None)
    elif date_col is not None:
        df["parsed_date"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        raise RuntimeError(f"No recognized date column in {list(df.columns)}")

    n_cp = df["portid"].nunique() if "portid" in df.columns else -1
    print(f"OK | rows={len(df)} | chokepoints={n_cp} | "
          f"range={df['parsed_date'].min().date()}..{df['parsed_date'].max().date()}")
    print(f"Columns: {list(df.columns)}")

    # Print key target chokepoint IDs + latest snapshot check
    if {"portid", "portname", "n_total"}.issubset(df.columns):
        cp_map = (
            df[["portid", "portname"]].drop_duplicates().sort_values("portid")
        )
        key_mask = cp_map["portname"].str.contains(
            "Suez|Bab|Mandeb|Panama|Hormuz|Taiwan|Malacca", case=False, na=False
        )
        print("Key chokepoints:")
        for _, row in cp_map[key_mask].iterrows():
            sub = df[df["portid"] == row["portid"]].sort_values("parsed_date")
            cols = [c for c in ("n_total", "n_container", "n_cargo", "n_tanker") if c in df.columns]
            # Check Mar 2026 vs Jan 2026 snapshot for Hormuz / overall sanity
            jan26 = sub[(sub["parsed_date"] >= "2026-01-01") & (sub["parsed_date"] < "2026-02-01")][cols].mean()
            mar26 = sub[(sub["parsed_date"] >= "2026-03-01") & (sub["parsed_date"] < "2026-04-01")][cols].mean()
            latest_dt = sub["parsed_date"].max().date()
            print(f"  {row['portid']:13s} | {row['portname']:26s} | latest={latest_dt} | "
                  f"Jan26_total={jan26.get('n_total', float('nan')):5.1f} | "
                  f"Mar26_total={mar26.get('n_total', float('nan')):5.1f} | "
                  f"Mar26_cargo={mar26.get('n_cargo', float('nan')):5.1f} | "
                  f"Mar26_tanker={mar26.get('n_tanker', float('nan')):5.1f}")
    return "OK"


def fetch_cmapss() -> str:
    print("\n=== [3/4] NASA C-MAPSS FD001 ===")
    cp_dir = RAW_DIR / "cmapss"
    cp_dir.mkdir(parents=True, exist_ok=True)
    for fname in CMAPSS_FILES:
        dest = cp_dir / fname
        if not dest.exists():
            download_file(f"{CMAPSS_BASE}/{fname}", dest)
    tr = pd.read_csv(cp_dir / "train_FD001.txt", sep=r"\s+", header=None)
    te = pd.read_csv(cp_dir / "test_FD001.txt", sep=r"\s+", header=None)
    rul = pd.read_csv(cp_dir / "RUL_FD001.txt", sep=r"\s+", header=None)
    sensor_stds = tr.iloc[:, 5:].std()
    n_const = int((sensor_stds == 0).sum())
    print(f"OK | train={tr.shape} (units={tr[0].nunique()}) | "
          f"test={te.shape} (units={te[0].nunique()}) | "
          f"RUL={rul.shape} | zero_std_sensors={n_const}")
    return "OK"


def check_gdelt() -> str:
    print("\n=== [4/4] GDELT Access Smoke Test ===")
    has_gac = bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))
    has_gcp_proj = bool(os.environ.get("GOOGLE_CLOUD_PROJECT"))
    print(f"Env | GOOGLE_APPLICATION_CREDENTIALS={has_gac} | GOOGLE_CLOUD_PROJECT={has_gcp_proj}")
    try:
        r = requests.get(
            GDELT_DOC_URL,
            params={
                "query": '"Strait of Hormuz" OR "Bab el-Mandeb"',
                "mode": "ArtList",
                "maxrecords": 5,
                "timespan": "1m",
                "format": "json",
            },
            headers=HEADERS,
            timeout=25,
        )
        ct = r.headers.get("Content-Type", "")
        if r.status_code == 200 and "json" in ct.lower():
            arts = r.json().get("articles", [])
            print(f"DOC 2.0 OK | status=200 | articles={len(arts)} | "
                  f"sample={arts[0]['title'][:70] if arts else 'NONE'}")
            return "DOC_2_0_OK"
        print(f"DOC 2.0 LIMITED | status={r.status_code} | ct={ct} | body={r.text[:140]!r}")
        return f"DOC_2_0_STATUS_{r.status_code}"
    except Exception as exc:
        print(f"DOC 2.0 FAIL | {exc}")
        return "DOC_2_0_FAIL"


def main() -> int:
    results = {}
    for name, fn in (
        ("gscpi", fetch_gscpi),
        ("portwatch", fetch_portwatch),
        ("cmapss", fetch_cmapss),
        ("gdelt", check_gdelt),
    ):
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = f"FAIL: {exc}"
            print(f"ERROR [{name}]: {exc}")

    print("\n=== SUMMARY ===")
    for k, v in results.items():
        print(f"  {k:10s}: {v}")
    # Fail exit code only if core tabular datasets fail (GDELT is diagnostic on Day 1)
    core_ok = all(results[k] == "OK" for k in ("gscpi", "portwatch", "cmapss"))
    return 0 if core_ok else 1


if __name__ == "__main__":
    sys.exit(main())
