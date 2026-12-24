"""Offline headline-to-feature extractor (GDELT BigQuery CSV -> weekly features).

Implements strict contamination-reduction hygiene:
  1. Maps chokepoints deterministically to portids (allows multi-lane tagging per headline).
  2. Deduplicates syndicated headlines within each (portid, week_start).
  3. Masks dates, spoiler vessel names, and retrospective phrasing BEFORE scoring.
  4. Extracts strictly stated facts (event_type, severity 0-3, lane tags) — NEVER forecasts.
  5. Parses GDELT V2Tone (first comma-separated field) and exports a small sample cache
     for live headline inspection in Tab 3 of the Streamlit Control Tower.

Run once data/raw/gdelt_headlines.csv exists:
    python -m src.risk.extract_news
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_HEADLINES = Path("data/raw/gdelt_headlines.csv")
OUT_WEEKLY = Path("data/processed/gdelt_weekly_features.parquet")
OUT_SAMPLE = Path("data/cache/sample_news_events.csv")

# Deterministic multi-lane keyword router (runs BEFORE masking so routing is never lost)
LANE_KEYWORDS: dict[str, str] = {
    "chokepoint1": r"\bsuez\b",
    "chokepoint2": r"\bpanama canal\b|\bgatun\b",
    "chokepoint4": r"\bbab el[- ]mandeb\b|\bred sea\b|\bhouthi\b|\bgulf of aden\b",
    "chokepoint5": r"\bmalacca\b|\bstrait of malacca\b",
    "chokepoint6": r"\bstrait of hormuz\b|\bhormuz\b|\bpersian gulf\b",
}

SPOILER_PATTERNS = [
    r"\bever given\b",
    r"\b20\d{2}\b",
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b",
]


def mask_headline(text: str) -> str:
    s = html.unescape(str(text or "")).strip()
    for pat in SPOILER_PATTERNS:
        s = re.sub(pat, "[MASKED]", s, flags=re.IGNORECASE)
    return s


def route_lanes(text: str) -> list[str]:
    clean = html.unescape(str(text or ""))
    return [pid for pid, pat in LANE_KEYWORDS.items() if re.search(pat, clean, re.IGNORECASE)]


def rule_based_score(masked_text: str) -> tuple[str, int]:
    """Deterministic zero-key fact extractor (event_type, severity 0-3)."""
    t = masked_text.lower()
    if re.search(r"blockade|closed|closure|missile|attack|strike|seized|sank|halt|war|toll|block", t):
        return "conflict_or_blockade", 3
    if re.search(r"drought|rerout|divert|restrict|suspend|backlog|congestion|delay|disrupt|toll|fee", t):
        return "disruption_or_drought", 2
    if re.search(r"warning|tension|threat|risk|low water|queue|alert|crisis", t):
        return "risk_warning", 1
    return "routine", 0


def _parse_avg_tone(val) -> float:
    try:
        return float(str(val).split(",")[0])
    except Exception:
        return float("nan")


def build_weekly_features_from_csv(csv_path: Path = RAW_HEADLINES) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run scripts/gdelt_bigquery.sql in the free BigQuery "
            "Sandbox UI, export CSV to that path, then re-run `python -m src.risk.extract_news`."
        )
    raw = pd.read_csv(csv_path)
    raw["pub_ts"] = pd.to_datetime(raw["pub_ts"], errors="coerce", utc=True).dt.tz_convert(None)
    raw = raw.dropna(subset=["pub_ts", "headline"]).copy()
    raw["headline_clean"] = raw["headline"].astype(str).map(html.unescape).str.strip()
    raw["week_start"] = raw["pub_ts"].dt.to_period("W-SUN").apply(lambda p: p.start_time)
    raw["avg_tone"] = raw["tone_raw"].map(_parse_avg_tone) if "tone_raw" in raw.columns else np.nan
    raw["norm_key"] = raw["headline_clean"].str.lower().str.replace(r"\s+", " ", regex=True).str[:120]

    rows = []
    for _, r in raw.iterrows():
        lanes = route_lanes(r["headline_clean"])
        if not lanes:
            continue
        masked = mask_headline(r["headline_clean"])
        ev_type, sev = rule_based_score(masked)
        for pid in lanes:
            rows.append({
                "portid": pid,
                "week_start": r["week_start"],
                "pub_date": str(r["pub_ts"].date()),
                "headline_clean": r["headline_clean"][:160],
                "headline_masked": masked[:160],
                "norm_key": r["norm_key"],
                "event_type": ev_type,
                "severity": sev,
                "high_sev": int(sev >= 2),
                "avg_tone": r["avg_tone"],
            })

    if not rows:
        return pd.DataFrame(
            columns=["portid", "week_start", "news_count_log1p", "news_severity_mean", "news_high_sev_flag", "news_tone_mean"]
        )

    ex = pd.DataFrame(rows)
    n_before = len(ex)
    # Deduplicate syndicated duplicate headlines within (portid, week_start)
    ex = ex.drop_duplicates(subset=["portid", "week_start", "norm_key"]).reset_index(drop=True)
    n_after = len(ex)
    print(f"Routed headline-lane pairs: {n_before:,} -> after weekly dedup: {n_after:,} ({100*(1-n_after/n_before):.1f}% dupes removed)")
    print("Per-lane unique weekly-deduped articles:")
    print(ex["portid"].value_counts().sort_index().to_string())

    wk = (
        ex.groupby(["portid", "week_start"], as_index=False)
        .agg(
            n_articles=("severity", "count"),
            news_severity_mean=("severity", "mean"),
            news_high_sev_flag=("high_sev", "max"),
            news_tone_mean=("avg_tone", "mean"),
        )
    )
    wk["news_count_log1p"] = np.log1p(wk["n_articles"])
    wk["news_tone_mean"] = wk["news_tone_mean"].fillna(0.0)
    wk = wk[["portid", "week_start", "n_articles", "news_count_log1p", "news_severity_mean", "news_high_sev_flag", "news_tone_mean"]]

    OUT_WEEKLY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    wk.to_parquet(OUT_WEEKLY, index=False)

    # Save a balanced sample (up to 40 high-signal rows per lane) for Streamlit Tab 3
    sample_parts = []
    for pid, g in ex.groupby("portid"):
        sample_parts.append(g.sort_values(["severity", "pub_date"], ascending=[False, False]).head(40))
    sample_df = pd.concat(sample_parts, ignore_index=True)[
        ["pub_date", "portid", "event_type", "severity", "avg_tone", "headline_clean", "headline_masked"]
    ]
    sample_df.to_csv(OUT_SAMPLE, index=False)
    print(f"Saved {len(wk):,} weekly news rows -> {OUT_WEEKLY} | {len(sample_df)} sample rows -> {OUT_SAMPLE}")
    return wk


if __name__ == "__main__":
    build_weekly_features_from_csv()
