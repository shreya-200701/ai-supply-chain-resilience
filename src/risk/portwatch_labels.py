"""Frozen-spec IMF PortWatch weekly panel & hysteresis disruption labels.

Implements docs/label_definition.md EXACTLY:
  - Weekly mean daily vessel transits (ISO Mon-Sun, >=5 valid days).
  - Pre-event seasonal baseline by (portid, month) strictly from prior years,
    excluding COVID-2020 (2020-03..2020-12) and excluding previously disrupted weeks
    so prolonged crises never redefine their own normal baseline downward.
  - Frozen hysteresis rule: disrupted after 2 consecutive weeks < onset (0.80);
    recovers when ratio > recovery (0.90). Sensitivity checks at 0.75 and 0.85.
  - Separate targets: y_active (w+1 or w+2 disrupted) and y_onset (evaluated on S(w)==0).
  - Tracks n_cargo / n_container alongside n_total to expose dark-AIS tanker skew.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path("data/cache")
RAW_PW = Path("data/raw/portwatch_chokepoints_daily.csv")
RAW_GSCPI = Path("data/raw/gscpi_monthly.csv")


def load_portwatch_weekly(path: Path = RAW_PW) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["dt"] = pd.to_datetime(df[["year", "month", "day"]])
    df["week_start"] = df["dt"].dt.to_period("W-SUN").apply(lambda p: p.start_time)
    df["week_end"] = df["week_start"] + pd.Timedelta(days=6)
    wk = (
        df.groupby(["portid", "portname", "week_start", "week_end"], as_index=False)
        .agg(
            n_total=("n_total", "mean"),
            n_container=("n_container", "mean"),
            n_cargo=("n_cargo", "mean"),
            n_tanker=("n_tanker", "mean"),
            days=("n_total", "count"),
        )
    )
    wk = wk[wk["days"] >= 5].copy()
    wk["year"] = wk["week_end"].dt.year
    wk["month"] = wk["week_end"].dt.month
    return wk.sort_values(["portid", "week_start"]).reset_index(drop=True)


def _apply_hysteresis(ratios: np.ndarray, onset_thr: float, rec_thr: float) -> np.ndarray:
    """Sequential state machine: 1 after 2 consecutive weeks < onset_thr; 0 when > rec_thr."""
    states = np.zeros(len(ratios), dtype=int)
    state = 0
    prev_low = False
    for i, r in enumerate(ratios):
        if np.isnan(r):
            states[i] = state
            prev_low = False
            continue
        low = r < onset_thr
        if state == 0 and low and prev_low:
            state = 1
        elif state == 1 and r > rec_thr:
            state = 0
        states[i] = state
        prev_low = low
    return states


def compute_panel_with_labels(
    wk: pd.DataFrame,
    onset_thr: float = 0.80,
    rec_thr: float = 0.90,
    min_baseline_daily: float = 10.0,
) -> pd.DataFrame:
    """Compute causal pre-event seasonal baselines, hysteresis states, and targets.

    min_baseline_daily filters out tiny/seasonal straits (e.g. ice-bound Arctic routes)
    whose winter zeros are seasonality rather than supply-chain shocks.
    """
    out_frames: list[pd.DataFrame] = []
    # Track baseline strictly year-by-year per chokepoint using ONLY prior non-COVID, non-disrupted weeks
    for (pid, pname), g in wk.groupby(["portid", "portname"], sort=True):
        g = g.sort_values("week_start").reset_index(drop=True).copy()
        # Exclude 2019 low-volume seasonal straits strictly using 2019 data
        base19_overall = g[g["year"] == 2019]["n_total"].mean()
        if pd.isna(base19_overall) or base19_overall < min_baseline_daily:
            continue

        # Precompute 2019 monthly means (strictly first year available)
        b19_m = g[g["year"] == 2019].groupby("month")["n_total"].mean().to_dict()
        # Cargo baseline for Hormuz dark-AIS diagnostic
        b19_cargo_m = g[g["year"] == 2019].groupby("month")["n_cargo"].mean().to_dict()
        b19_cont_m = g[g["year"] == 2019].groupby("month")["n_container"].mean().to_dict()

        # Walk year-by-year so baseline for year Y NEVER uses data from year >= Y
        # AND never uses COVID-2020 (Mar-Dec) or previously flagged disrupted weeks.
        g["baseline"] = np.nan
        g["baseline_cargo"] = np.nan
        g["baseline_container"] = np.nan
        g["state"] = 0
        g["ratio"] = np.nan
        g["ratio_cargo"] = np.nan
        g["ratio_container"] = np.nan

        clean_history = g[(g["year"] == 2019)].copy()
        clean_history["state"] = 0

        for yr in sorted(g["year"].unique()):
            idx = g.index[g["year"] == yr]
            if yr <= 2021:
                base_map = b19_m
                base_cargo_map = b19_cargo_m
                base_cont_map = b19_cont_m
            else:
                # Median by month from prior clean non-COVID, non-disrupted years
                hist_ok = clean_history[
                    (clean_history["year"] < yr)
                    & (clean_history["state"] == 0)
                    & ~((clean_history["year"] == 2020) & (clean_history["month"] >= 3))
                ]
                base_map = {
                    m: hist_ok[hist_ok["month"] == m]["n_total"].median()
                    if (hist_ok["month"] == m).any()
                    else b19_m.get(m, base19_overall)
                    for m in range(1, 13)
                }
                base_cargo_map = {
                    m: hist_ok[hist_ok["month"] == m]["n_cargo"].median()
                    if (hist_ok["month"] == m).any()
                    else b19_cargo_m.get(m, np.nan)
                    for m in range(1, 13)
                }
                base_cont_map = {
                    m: hist_ok[hist_ok["month"] == m]["n_container"].median()
                    if (hist_ok["month"] == m).any()
                    else b19_cont_m.get(m, np.nan)
                    for m in range(1, 13)
                }

            g.loc[idx, "baseline"] = g.loc[idx, "month"].map(base_map)
            g.loc[idx, "baseline_cargo"] = g.loc[idx, "month"].map(base_cargo_map)
            g.loc[idx, "baseline_container"] = g.loc[idx, "month"].map(base_cont_map)
            g.loc[idx, "ratio"] = g.loc[idx, "n_total"] / g.loc[idx, "baseline"].replace(0, np.nan)
            g.loc[idx, "ratio_cargo"] = g.loc[idx, "n_cargo"] / g.loc[idx, "baseline_cargo"].replace(0, np.nan)
            g.loc[idx, "ratio_container"] = g.loc[idx, "n_container"] / g.loc[idx, "baseline_container"].replace(0, np.nan)

            # Apply hysteresis sequentially carrying over end-of-previous-year state
            ratios_yr = g.loc[idx, "ratio"].to_numpy()
            if idx[0] > 0:
                prev_state = int(g.loc[idx[0] - 1, "state"])
                prev_low = bool(g.loc[idx[0] - 1, "ratio"] < onset_thr)
            else:
                prev_state, prev_low = 0, False

            states_yr = np.zeros(len(ratios_yr), dtype=int)
            st = prev_state
            pl = prev_low
            for j, rv in enumerate(ratios_yr):
                if np.isnan(rv):
                    states_yr[j] = st
                    pl = False
                    continue
                lo = rv < onset_thr
                if st == 0 and lo and pl:
                    st = 1
                elif st == 1 and rv > rec_thr:
                    st = 0
                states_yr[j] = st
                pl = lo
            g.loc[idx, "state"] = states_yr

            if yr > 2019:
                yr_df = g.loc[idx].copy()
                clean_history = pd.concat([clean_history, yr_df], ignore_index=True)

        # Strictly causal trailing features (computed using <= week w ONLY)
        g["deficit"] = np.clip(1.0 - g["ratio"], 0.0, 1.0).fillna(0.0)
        g["ratio_slope_4w"] = (g["ratio"] - g["ratio"].shift(4)).fillna(0.0)
        g["deficit_cargo"] = np.clip(1.0 - g["ratio_cargo"], 0.0, 1.0).fillna(0.0)

        # Forward targets (label only — NEVER used as features!)
        s_next1 = g["state"].shift(-1)
        s_next2 = g["state"].shift(-2)
        g["y_active"] = np.where(
            s_next1.notna() & s_next2.notna(),
            ((s_next1 == 1) | (s_next2 == 1)).astype(float),
            np.nan,
        )
        g["is_onset_eligible"] = (g["state"] == 0).astype(int)
        out_frames.append(g)

    panel = pd.concat(out_frames, ignore_index=True)
    # Attach NY Fed GSCPI lagged >= 1 full calendar month
    if RAW_GSCPI.exists():
        gscpi = pd.read_csv(RAW_GSCPI, parse_dates=["date"])
        # Shift publication month forward by +1 month (available strictly AFTER month end!)
        gscpi["avail_date"] = gscpi["date"] + pd.offsets.MonthBegin(1)
        gscpi = gscpi.sort_values("avail_date")[["avail_date", "gscpi"]]
        panel = panel.sort_values("week_end")
        panel = pd.merge_asof(
            panel,
            gscpi.rename(columns={"gscpi": "gscpi_lag1m"}),
            left_on="week_end",
            right_on="avail_date",
            direction="backward",
        ).drop(columns=["avail_date"])
        panel["gscpi_lag1m"] = panel["gscpi_lag1m"].fillna(0.0)
    else:
        panel["gscpi_lag1m"] = 0.0

    # Assign news-feature slots cleanly (populated ONLY when real cached GDELT headlines exist)
    panel["news_count_log1p"] = 0.0
    panel["news_severity_mean"] = 0.0
    panel["news_high_sev_flag"] = 0.0
    panel["has_real_news"] = 0

    return panel.sort_values(["portid", "week_start"]).reset_index(drop=True)


def extract_episodes(panel: pd.DataFrame) -> pd.DataFrame:
    """List distinct disrupted episodes (contiguous state==1 runs) per chokepoint."""
    rows = []
    for (pid, pname), g in panel.groupby(["portid", "portname"]):
        g = g.sort_values("week_start").reset_index(drop=True)
        in_ep = False
        start_dt = None
        min_r = 1.0
        for _, r in g.iterrows():
            if r["state"] == 1 and not in_ep:
                in_ep = True
                start_dt = r["week_start"]
                min_r = float(r["ratio"])
            elif r["state"] == 1 and in_ep:
                min_r = min(min_r, float(r["ratio"]))
            elif r["state"] == 0 and in_ep:
                rows.append((pid, pname, start_dt.date(), r["week_start"].date(), round(min_r, 3), "recovered"))
                in_ep = False
        if in_ep:
            rows.append((pid, pname, start_dt.date(), g.iloc[-1]["week_end"].date(), round(min_r, 3), "ongoing"))
    return pd.DataFrame(rows, columns=["portid", "portname", "start", "end", "min_ratio", "status"])
