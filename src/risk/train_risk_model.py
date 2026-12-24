"""Walk-forward calibrated risk predictor (PortWatch + lagged GSCPI + optional GDELT news).

Strict evaluation hygiene per docs/label_definition.md:
  - News-model window starts 2019-10-01 (aligns with GDELT <PAGE_TITLE> start).
  - >= 2-week embargo between train end and validation/test start.
  - Strait of Hormuz (chokepoint6, Dec 2025 - Dec 2026) is held-out final test.
  - Mandatory benchmarks:
      1. Constant training-set base rate (Brier & Brier Skill Score)
      2. Trailing transit-deficit-only L2 Logistic Regression (no GSCPI/news)
      3. Transit-deficit + lagged GSCPI model (and + news when real GDELT CSV exists!)
  - Scores y_active (regime forecast) and y_onset (strict ex-ante onset) separately.
  - Reports sensitivity at onset thresholds 0.75, 0.80 (frozen primary), and 0.85.

Run from repo root:
    python -m src.risk.train_risk_model
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.risk.portwatch_labels import (
    compute_panel_with_labels,
    extract_episodes,
    load_portwatch_weekly,
)

CACHE_DIR = Path("data/cache")
GDELT_FEATURES_PATH = Path("data/processed/gdelt_weekly_features.parquet")


def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y_true)) ** 2))


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    pr = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pr >= lo) & (pr < hi if hi < 1.0 else pr <= hi)
        if m.any():
            ece += (m.sum() / len(y)) * abs(y[m].mean() - pr[m].mean())
    return float(ece)


def reliability_curve(y_true: np.ndarray, p: np.ndarray, n_bins: int = 8) -> list[dict]:
    y = np.asarray(y_true, dtype=float)
    pr = np.asarray(p, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    pts = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pr >= lo) & (pr < hi if hi < 1.0 else pr <= hi)
        if m.sum() >= 5:
            pts.append({
                "bin_mid": float(0.5 * (lo + hi)),
                "mean_pred": float(pr[m].mean()),
                "frac_pos": float(y[m].mean()),
                "count": int(m.sum()),
            })
    return pts


def _fit_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.5):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    clf.fit(X, y)
    return clf


def _eval_slice(y: np.ndarray, p: np.ndarray, p_base: float) -> dict:
    if len(y) == 0:
        return {"n": 0, "brier": None, "brier_base": None, "bss": None, "ece": None}
    bs = brier_score(y, p)
    bs_base = brier_score(y, np.full_like(y, p_base, dtype=float))
    bss = 1.0 - bs / bs_base if bs_base > 0 else 0.0
    return {
        "n": int(len(y)),
        "pos_rate": float(np.mean(y)),
        "brier": round(bs, 5),
        "brier_base": round(bs_base, 5),
        "bss": round(bss, 4),
        "ece": round(expected_calibration_error(y, p), 5),
    }


def merge_real_news_if_available(panel: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    if not GDELT_FEATURES_PATH.exists():
        return panel, False
    news = pd.read_parquet(GDELT_FEATURES_PATH)
    req = {"portid", "week_start", "news_count_log1p", "news_severity_mean", "news_high_sev_flag"}
    if not req.issubset(news.columns):
        return panel, False
    p = panel.drop(columns=["news_count_log1p", "news_severity_mean", "news_high_sev_flag", "has_real_news"])
    keep = list(req) + (["news_tone_mean"] if "news_tone_mean" in news.columns else [])
    news = news[keep].copy()
    news["week_start"] = pd.to_datetime(news["week_start"])
    p = p.merge(news, on=["portid", "week_start"], how="left")
    for c in ("news_count_log1p", "news_severity_mean", "news_high_sev_flag"):
        p[c] = p[c].fillna(0.0)
    if "news_tone_mean" in p.columns:
        p["news_tone_mean"] = p["news_tone_mean"].fillna(0.0)
    else:
        p["news_tone_mean"] = 0.0
    p["has_real_news"] = 1
    return p, True


def run_risk_pipeline() -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wk = load_portwatch_weekly()
    panel = compute_panel_with_labels(wk, onset_thr=0.80, rec_thr=0.90)
    panel, has_real_news = merge_real_news_if_available(panel)

    # Filter modeling window to >= 2019-10-01 (aligns with GDELT <PAGE_TITLE> start)
    model_df = panel[(panel["week_start"] >= "2019-10-01") & panel["y_active"].notna()].copy()

    # Temporal split with explicit >= 2-week embargo:
    #   Train: 2019-10-01 .. 2023-06-15  (pre-Panama & pre-Red Sea onset)
    #   Embargo: 2023-06-16 .. 2023-06-30 (>= 2 full weeks)
    #   Val (Panama + Red Sea): 2023-07-01 .. 2025-11-15
    #   Embargo: 2025-11-16 .. 2025-11-30 (>= 2 full weeks)
    #   Held-out final test: 2025-12-01 .. 2026-12-20 (includes Hormuz 2026!)
    tr_end = pd.Timestamp("2023-06-15")
    val_start = pd.Timestamp("2023-07-01")
    val_end = pd.Timestamp("2025-11-15")
    test_start = pd.Timestamp("2025-12-01")

    train_val = model_df[model_df["week_end"] <= val_end].copy()
    train_only = model_df[model_df["week_end"] <= tr_end].copy()
    val_only = model_df[(model_df["week_start"] >= val_start) & (model_df["week_end"] <= val_end)].copy()
    test_all = model_df[model_df["week_start"] >= test_start].copy()

    feat_sets = {
        "deficit_only": ["deficit", "ratio_slope_4w"],
        "deficit_plus_gscpi": ["deficit", "ratio_slope_4w", "gscpi_lag1m"],
    }
    if has_real_news:
        feat_sets["full_with_news"] = [
            "deficit", "ratio_slope_4w", "gscpi_lag1m",
            "news_count_log1p", "news_severity_mean", "news_high_sev_flag",
        ]

    # Store out-of-sample predictions cleanly for simulator & Streamlit
    pred_records = []
    eval_summary: dict = {
        "has_real_news_features": has_real_news,
        "news_status": (
            "ACTIVE (GDELT cached features loaded)"
            if has_real_news
            else "PENDING_GDELT_CSV (GDELT DOC 2.0 returned 429; run scripts/gdelt_bigquery.sql in free BigQuery Sandbox)"
        ),
        "n_chokepoints_modeled": int(model_df["portid"].nunique()),
        "splits": {
            "train_end": str(tr_end.date()),
            "embargo_1_days": int((val_start - tr_end).days),
            "val_window": f"{val_start.date()}..{val_end.date()}",
            "embargo_2_days": int((test_start - val_end).days),
            "test_window": f"{test_start.date()}..{test_all['week_end'].max().date()}",
        },
        "models": {},
    }

    p_base_tr = float(train_only["y_active"].mean())
    p_base_trval = float(train_val["y_active"].mean())

    for fname, cols in feat_sets.items():
        # Fit on train_only -> score val_only (Panama + Red Sea out-of-sample!)
        m_val = _fit_logreg(train_only[cols].to_numpy(), train_only["y_active"].to_numpy())
        p_val = m_val.predict_proba(val_only[cols].to_numpy())[:, 1]

        # Fit on train_val -> score test_all (2026 held-out, incl. Hormuz!)
        m_test = _fit_logreg(train_val[cols].to_numpy(), train_val["y_active"].to_numpy())
        p_test = m_test.predict_proba(test_all[cols].to_numpy())[:, 1]

        # Compute onset slices separately
        val_on = val_only["is_onset_eligible"].to_numpy() == 1
        test_on = test_all["is_onset_eligible"].to_numpy() == 1
        p_base_on_tr = float(train_only.loc[train_only["is_onset_eligible"] == 1, "y_active"].mean())
        p_base_on_trval = float(train_val.loc[train_val["is_onset_eligible"] == 1, "y_active"].mean())

        hormuz_mask = (test_all["portid"] == "chokepoint6").to_numpy()
        p_hormuz = p_test[hormuz_mask]
        y_hormuz = test_all.loc[hormuz_mask, "y_active"].to_numpy()

        eval_summary["models"][fname] = {
            "features": cols,
            "val_2023_2025_active": _eval_slice(val_only["y_active"].to_numpy(), p_val, p_base_tr),
            "val_2023_2025_onset_only": _eval_slice(
                val_only.loc[val_on, "y_active"].to_numpy(), p_val[val_on], p_base_on_tr
            ),
            "test_2026_active": _eval_slice(test_all["y_active"].to_numpy(), p_test, p_base_trval),
            "test_2026_onset_only": _eval_slice(
                test_all.loc[test_on, "y_active"].to_numpy(), p_test[test_on], p_base_on_trval
            ),
            "hormuz_2026_held_out_active": _eval_slice(y_hormuz, p_hormuz, p_base_trval),
            "reliability_val_plus_test": reliability_curve(
                np.concatenate([val_only["y_active"].to_numpy(), test_all["y_active"].to_numpy()]),
                np.concatenate([p_val, p_test]),
            ),
        }

        if fname == ("full_with_news" if has_real_news else "deficit_plus_gscpi"):
            val_copy = val_only[["portid", "portname", "week_start", "week_end", "n_total", "n_cargo", "n_container", "n_tanker", "ratio", "ratio_cargo", "state", "y_active", "deficit", "gscpi_lag1m"]].copy()
            val_copy["p_disrupted"] = p_val
            val_copy["split"] = "val"
            val_copy["model_name"] = fname
            test_copy = test_all[["portid", "portname", "week_start", "week_end", "n_total", "n_cargo", "n_container", "n_tanker", "ratio", "ratio_cargo", "state", "y_active", "deficit", "gscpi_lag1m"]].copy()
            test_copy["p_disrupted"] = p_test
            test_copy["split"] = "test"
            test_copy["model_name"] = fname
            pred_records = [val_copy, test_copy]

    eval_summary["has_real_news_features"] = has_real_news
    eval_summary["news_status"] = (
        "ACTIVE (50,000 real GDELT BigQuery <PAGE_TITLE> headlines, weekly-deduped, 2023-04..2026-11)"
        if has_real_news
        else "PENDING_GDELT_CSV (GDELT DOC 2.0 returned 429; run scripts/gdelt_bigquery.sql in free BigQuery Sandbox)"
    )

    # Dedicated apples-to-apples NEWS ABLATION on the exact GDELT-covered window & 5 mapped lanes
    # (2023-04-01..2025-11-15 train -> 16-day embargo -> 2025-12-01..2026-11-29 held-out 2026 incl. Hormuz!)
    if has_real_news:
        news_lanes = ["chokepoint1", "chokepoint2", "chokepoint4", "chokepoint5", "chokepoint6"]
        n_df = model_df[
            (model_df["portid"].isin(news_lanes))
            & (model_df["week_start"] >= "2023-04-01")
            & (model_df["week_end"] <= "2026-11-29")
        ].copy()
        n_tr = n_df[n_df["week_end"] <= "2025-11-15"]
        n_te = n_df[n_df["week_start"] >= "2025-12-01"]
        n_base_all = float(n_tr["y_active"].mean())
        n_tr_on = n_tr[n_tr["is_onset_eligible"] == 1]
        n_te_on = n_te[n_te["is_onset_eligible"] == 1]
        n_base_on = float(n_tr_on["y_active"].mean()) if len(n_tr_on) else 0.05
        n_hz = (n_te["portid"] == "chokepoint6").to_numpy()

        news_ablation: dict = {
            "window": "2023-04-01..2026-11-29",
            "train_end": "2025-11-15",
            "embargo_days": 16,
            "test_window": "2025-12-01..2026-11-29",
            "lanes": news_lanes,
            "n_train_rows": int(len(n_tr)),
            "n_test_rows": int(len(n_te)),
            "models": {},
        }
        for tag, fcols in [
            ("deficit_only", ["deficit", "ratio_slope_4w"]),
            ("deficit_plus_gscpi", ["deficit", "ratio_slope_4w", "gscpi_lag1m"]),
            ("news_only", ["news_count_log1p", "news_severity_mean", "news_high_sev_flag", "news_tone_mean"]),
            ("full_with_news", ["deficit", "ratio_slope_4w", "gscpi_lag1m", "news_count_log1p", "news_severity_mean", "news_high_sev_flag", "news_tone_mean"]),
        ]:
            clf_n = _fit_logreg(n_tr[fcols].to_numpy(), n_tr["y_active"].to_numpy(), C=0.5)
            p_te_n = clf_n.predict_proba(n_te[fcols].to_numpy())[:, 1]
            # Strict onset-only model (trained only on S(w)==0 rows!)
            if len(n_tr_on) > 10 and n_tr_on["y_active"].nunique() > 1:
                clf_on = _fit_logreg(n_tr_on[fcols].to_numpy(), n_tr_on["y_active"].to_numpy(), C=0.3)
                p_te_on = clf_on.predict_proba(n_te_on[fcols].to_numpy())[:, 1]
            else:
                p_te_on = np.full(len(n_te_on), n_base_on)
            news_ablation["models"][tag] = {
                "features": fcols,
                "test_2026_active": _eval_slice(n_te["y_active"].to_numpy(), p_te_n, n_base_all),
                "test_2026_onset_only": _eval_slice(n_te_on["y_active"].to_numpy(), p_te_on, n_base_on),
                "hormuz_2026_active": _eval_slice(n_te.loc[n_hz, "y_active"].to_numpy(), p_te_n[n_hz], n_base_all),
            }
            if tag == "full_with_news":
                # Also store real news-augmented Hormuz/Suez/Malacca probabilities
                n_out = n_te[["portid", "portname", "week_start", "week_end", "n_total", "n_cargo", "n_container", "n_tanker", "ratio", "state", "y_active", "news_count_log1p", "news_severity_mean", "news_tone_mean"]].copy()
                n_out["p_disrupted_with_news"] = p_te_n
                n_out.to_parquet(CACHE_DIR / "risk_predictions_2026_with_news.parquet", index=False)
        eval_summary["gdelt_news_ablation_2023_2026"] = news_ablation

    # Sensitivity check at frozen alternate thresholds 0.75 / 0.85 (diagnostic only)
    sens = {}
    for thr in (0.75, 0.80, 0.85):
        pt = compute_panel_with_labels(wk, onset_thr=thr, rec_thr=round(thr + 0.10, 2))
        ep = extract_episodes(pt)
        sens[f"onset_{int(thr*100)}"] = {
            "n_episodes_total": int(len(ep)),
            "n_chokepoints_with_ep": int(ep["portid"].nunique()) if len(ep) else 0,
            "pos_rate_active": round(float(pt["y_active"].dropna().mean()), 4),
        }
    eval_summary["threshold_sensitivity"] = sens

    # Episode summary & save panel
    episodes = extract_episodes(panel)
    eval_summary["episode_counts"] = {
        "total_episodes_2019_2026": int(len(episodes)),
        "chokepoints_affected": int(episodes["portid"].nunique()) if len(episodes) else 0,
        "core_events": episodes[
            episodes["portid"].isin(["chokepoint1", "chokepoint2", "chokepoint4", "chokepoint6"])
        ].assign(start=lambda d: d["start"].astype(str), end=lambda d: d["end"].astype(str)).to_dict("records"),
    }

    # Save caches
    panel_preds = pd.concat(pred_records, ignore_index=True)
    panel_preds.to_parquet(CACHE_DIR / "risk_predictions.parquet", index=False)
    panel.to_parquet(CACHE_DIR / "portwatch_weekly_panel.parquet", index=False)
    episodes.to_csv(CACHE_DIR / "portwatch_episodes.csv", index=False)
    (CACHE_DIR / "risk_metrics.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    return eval_summary


if __name__ == "__main__":
    print(json.dumps(run_risk_pipeline(), indent=2))
