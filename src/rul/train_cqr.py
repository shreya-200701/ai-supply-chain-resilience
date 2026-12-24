"""Train LightGBM point & quantile RUL models + MAPIE v1+ CQR on NASA C-MAPSS FD001.

Strict unit_id split (60 train / 20 CQR calib / 20 unseen fleet simulation).
Exports lightweight precomputed caches to data/cache/ for fast Streamlit runtime.

Run from repo root:
    python -m src.rul.train_cqr
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from mapie.regression import ConformalizedQuantileRegressor

from src.rul.features import (
    build_causal_features,
    load_cmapss_fd001,
    select_informative_sensors,
    split_unit_ids,
)

QUANTILE_LADDER = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
CACHE_DIR = Path("data/cache")
PROC_DIR = Path("data/processed")


def nasa_phm_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric PHM08 score: late predictions (d > 0) penalized harder than early."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(s))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def make_quantile_lgbm(alpha: float, seed: int) -> LGBMRegressor:
    # boost_from_average=False avoids LightGBM's upper-plateau collapse at RUL_max=125
    # where init_score == 125.0 stalls pinball-loss tree splits for alpha >= 0.65.
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=260,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        boost_from_average=False,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def make_point_lgbm(seed: int) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression",
        n_estimators=260,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def clamp_and_sort_quantiles(q_mat: np.ndarray, rul_cap: float) -> np.ndarray:
    """Clamp to [0, rul_cap] and enforce non-decreasing quantiles across columns."""
    clipped = np.clip(q_mat, 0.0, rul_cap)
    return np.sort(clipped, axis=1)


def compute_unit_level_coverage(
    df: pd.DataFrame,
    lo_col: str,
    hi_col: str,
    window: tuple[float, float],
) -> dict[str, float]:
    """Coverage aggregated per engine inside the actionable RUL window."""
    sub = df[(df["true_rul_raw"] >= window[0]) & (df["true_rul_raw"] <= window[1])].copy()
    sub["covered"] = (sub["true_rul_raw"] >= sub[lo_col]) & (sub["true_rul_raw"] <= sub[hi_col])
    sub["width"] = sub[hi_col] - sub[lo_col]
    per_unit = sub.groupby("unit_id").agg(cov=("covered", "mean"), width=("width", "mean"))
    return {
        "n_units": int(len(per_unit)),
        "n_rows": int(len(sub)),
        "pooled_coverage": float(sub["covered"].mean()),
        "unit_mean_coverage": float(per_unit["cov"].mean()),
        "unit_min_coverage": float(per_unit["cov"].min()),
        "unit_median_coverage": float(per_unit["cov"].median()),
        "mean_width_cycles": float(sub["width"].mean()),
    }


# Threshold on predicted point RUL (strictly X-derived -> zero y-leakage)
# separating the capped-125 healthy plateau from the active degradation regime.
MONDRIAN_PRED_CUTOFF = 105.0


def fit_mondrian_cqr_margins(
    q_lo_cal: np.ndarray,
    q_hi_cal: np.ndarray,
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    target_coverage: float,
    cutoff: float = MONDRIAN_PRED_CUTOFF,
) -> dict[str, float]:
    """Romano et al. (2019) split-CQR conformity margins conditioned on pred_rul < cutoff."""
    lo, hi = np.minimum(q_lo_cal, q_hi_cal), np.maximum(q_lo_cal, q_hi_cal)
    scores = np.maximum(lo - y_cal, y_cal - hi)

    def _q_finite(s: np.ndarray) -> float:
        n = len(s)
        level = min(1.0, target_coverage * (n + 1) / n)
        return float(np.quantile(s, level))

    active = pred_cal < cutoff
    return {
        "q_active": _q_finite(scores[active]),
        "q_plateau": _q_finite(scores[~active]),
        "q_global": _q_finite(scores),
        "cutoff": float(cutoff),
    }


def apply_mondrian_cqr(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    pred_pt: np.ndarray,
    margins: dict[str, float],
    rul_cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi)
    adj = np.where(pred_pt < margins["cutoff"], margins["q_active"], margins["q_plateau"])
    return np.clip(lo - adj, 0.0, rul_cap), np.clip(hi + adj, 0.0, rul_cap)


def predict_bundle(
    bundle: dict,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Run point, Mondrian CQR80/CQR90, and monotonic conformalized quantile ladder."""
    rul_cap = float(bundle["rul_cap"])
    pt = np.clip(bundle["point_model"].predict(X), 0.0, rul_cap)

    q_raw = np.column_stack([bundle["q_models"][q].predict(X) for q in QUANTILE_LADDER])
    q_raw = clamp_and_sort_quantiles(q_raw, rul_cap)

    lo80, hi80 = apply_mondrian_cqr(
        q_raw[:, QUANTILE_LADDER.index(0.10)],
        q_raw[:, QUANTILE_LADDER.index(0.90)],
        pt,
        bundle["mondrian_cqr80"],
        rul_cap,
    )
    lo90, hi90 = apply_mondrian_cqr(
        q_raw[:, QUANTILE_LADDER.index(0.05)],
        q_raw[:, QUANTILE_LADDER.index(0.95)],
        pt,
        bundle["mondrian_cqr90"],
        rul_cap,
    )

    # Enforce strict nesting: lo90 <= lo80 <= hi80 <= hi90
    lo80, hi80 = np.minimum(lo80, hi80), np.maximum(lo80, hi80)
    lo90 = np.minimum(np.minimum(lo90, hi90), lo80)
    hi90 = np.maximum(np.maximum(lo90, hi90), hi80)

    # Anchor outer tails (q05, q95) to CQR90 & (q10, q90) to CQR80, keep ladder sorted
    q_cal = q_raw.copy()
    q_cal[:, QUANTILE_LADDER.index(0.05)] = lo90
    q_cal[:, QUANTILE_LADDER.index(0.95)] = hi90
    q_cal[:, QUANTILE_LADDER.index(0.10)] = lo80
    q_cal[:, QUANTILE_LADDER.index(0.90)] = hi80
    q_cal = clamp_and_sort_quantiles(q_cal, rul_cap)

    out = {
        "pred_rul": pt,
        "cqr80_lo": lo80,
        "cqr80_hi": hi80,
        "cqr90_lo": lo90,
        "cqr90_hi": hi90,
    }
    for j, q in enumerate(QUANTILE_LADDER):
        out[f"q{int(round(q * 100)):02d}"] = q_cal[:, j]
    return pd.DataFrame(out, index=X.index)


def run_pipeline(config_path: str | Path = "configs/plant_bom.yaml") -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(cfg["simulation"]["base_seed"])
    split_cfg = cfg["fleet"]["split_by_unit_id"]
    rul_cap = float(cfg["fleet"]["rul_max_cap"])
    action_win = tuple(float(v) for v in cfg["fleet"]["cqr_action_window"])

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    train_all, test_all, test_rul_raw = load_cmapss_fd001()
    u_train, u_calib, u_sim = split_unit_ids(
        train_all["unit_id"].to_numpy(),
        train_n=int(split_cfg["train_units"]),
        calib_n=int(split_cfg["calib_units"]),
        sim_n=int(split_cfg["sim_units"]),
        seed=seed,
    )

    df_train = train_all[train_all["unit_id"].isin(u_train)].copy()
    df_calib = train_all[train_all["unit_id"].isin(u_calib)].copy()
    df_sim = train_all[train_all["unit_id"].isin(u_sim)].copy()

    # Select informative sensors using ONLY the 60-unit training split
    active_sensors = select_informative_sensors(df_train, min_std=1e-3)

    X_train = build_causal_features(df_train, active_sensors)
    y_train = np.clip(df_train["true_rul_raw"].to_numpy(), 0.0, rul_cap)

    X_calib = build_causal_features(df_calib, active_sensors)
    y_calib = np.clip(df_calib["true_rul_raw"].to_numpy(), 0.0, rul_cap)

    X_sim = build_causal_features(df_sim, active_sensors)

    # Build official test features causally across each truncated trajectory, then take last cycle
    X_test_full = build_causal_features(test_all, active_sensors)
    last_idx = test_all.groupby("unit_id")["cycle"].idxmax().sort_values()
    test_last = test_all.loc[last_idx].sort_values("unit_id").reset_index(drop=True)
    X_test_last = X_test_full.loc[test_last.index if False else test_all.loc[last_idx].sort_values("unit_id").index].reset_index(drop=True)
    y_test_capped = np.clip(test_rul_raw, 0.0, rul_cap)

    # 1. Point RUL model (squared error)
    point_model = make_point_lgbm(seed)
    point_model.fit(X_train, y_train)

    # 2. Full quantile ladder (used for both Mondrian split-CQR & P3 CVaR sampling)
    q_models: dict[float, LGBMRegressor] = {}
    for i, q in enumerate(QUANTILE_LADDER):
        m = make_quantile_lgbm(q, seed + 10 + i)
        m.fit(X_train, y_train)
        q_models[q] = m

    # Zero-leakage Mondrian CQR margins conditioned on pred_rul < MONDRIAN_PRED_CUTOFF
    pred_calib = np.clip(point_model.predict(X_calib), 0.0, rul_cap)
    mondrian_cqr80 = fit_mondrian_cqr_margins(
        np.clip(q_models[0.10].predict(X_calib), 0.0, rul_cap),
        np.clip(q_models[0.90].predict(X_calib), 0.0, rul_cap),
        y_calib,
        pred_calib,
        target_coverage=0.80,
    )
    mondrian_cqr90 = fit_mondrian_cqr_margins(
        np.clip(q_models[0.05].predict(X_calib), 0.0, rul_cap),
        np.clip(q_models[0.95].predict(X_calib), 0.0, rul_cap),
        y_calib,
        pred_calib,
        target_coverage=0.90,
    )

    # 3. Also evaluate MAPIE v1+ Global CQR as comparison baseline (illustrates plateau dilution)
    mapie_cqr80 = ConformalizedQuantileRegressor(
        estimator=make_quantile_lgbm(0.5, seed),
        confidence_level=0.80,
        prefit=False,
    )
    mapie_cqr80.fit(X_train, y_train)
    mapie_cqr80.conformalize(X_calib, y_calib)
    _, mapie_pis80_sim = mapie_cqr80.predict_interval(X_sim)
    m_lo80 = np.clip(mapie_pis80_sim[:, 0, 0], 0.0, rul_cap)
    m_hi80 = np.clip(mapie_pis80_sim[:, 1, 0], 0.0, rul_cap)
    m_win_mask = (df_sim["true_rul_raw"].to_numpy() >= action_win[0]) & (
        df_sim["true_rul_raw"].to_numpy() <= action_win[1]
    )
    y_sim_cap = np.clip(df_sim["true_rul_raw"].to_numpy(), 0.0, rul_cap)
    mapie_global_diag = {
        "cqr80_sim_pooled_cov": float(((y_sim_cap >= m_lo80) & (y_sim_cap <= m_hi80)).mean()),
        "cqr80_sim_action_win_cov": float(
            ((y_sim_cap[m_win_mask] >= m_lo80[m_win_mask]) & (y_sim_cap[m_win_mask] <= m_hi80[m_win_mask])).mean()
        ),
        "cqr80_sim_action_win_width": float((m_hi80[m_win_mask] - m_lo80[m_win_mask]).mean()),
    }

    bundle = {
        "point_model": point_model,
        "q_models": q_models,
        "mondrian_cqr80": mondrian_cqr80,
        "mondrian_cqr90": mondrian_cqr90,
        "active_sensors": active_sensors,
        "feature_names": list(X_train.columns),
        "rul_cap": rul_cap,
    }

    # Predict on held-out 20-unit fleet pool and official test_FD001 last cycles
    sim_preds = predict_bundle(bundle, X_sim)
    sim_out = pd.concat(
        [df_sim[["unit_id", "cycle", "true_rul_raw"]].reset_index(drop=True),
         sim_preds.reset_index(drop=True)],
        axis=1,
    )
    sim_out["true_rul_capped"] = np.clip(sim_out["true_rul_raw"], 0.0, rul_cap)

    test_preds = predict_bundle(bundle, X_test_last)
    test_out = pd.concat(
        [test_last[["unit_id", "cycle"]].reset_index(drop=True),
         pd.Series(test_rul_raw, name="true_rul_raw"),
         pd.Series(y_test_capped, name="true_rul_capped"),
         test_preds.reset_index(drop=True)],
        axis=1,
    )

    # Evaluate honestly on BOTH capped-125 and raw targets
    cov80_sim_all = (
        (sim_out["true_rul_capped"] >= sim_out["cqr80_lo"])
        & (sim_out["true_rul_capped"] <= sim_out["cqr80_hi"])
    ).mean()
    cov90_sim_all = (
        (sim_out["true_rul_capped"] >= sim_out["cqr90_lo"])
        & (sim_out["true_rul_capped"] <= sim_out["cqr90_hi"])
    ).mean()
    cov80_test = (
        (test_out["true_rul_capped"] >= test_out["cqr80_lo"])
        & (test_out["true_rul_capped"] <= test_out["cqr80_hi"])
    ).mean()
    cov90_test = (
        (test_out["true_rul_capped"] >= test_out["cqr90_lo"])
        & (test_out["true_rul_capped"] <= test_out["cqr90_hi"])
    ).mean()

    metrics = {
        "split": {
            "seed": seed,
            "train_units": len(u_train),
            "calib_units": len(u_calib),
            "sim_units": len(u_sim),
            "n_active_sensors": len(active_sensors),
            "active_sensors": active_sensors,
            "n_features": int(X_train.shape[1]),
            "rul_cap": rul_cap,
        },
        "official_test_fd001": {
            "n_units": int(len(test_out)),
            "rmse_capped125": rmse(y_test_capped, test_out["pred_rul"]),
            "mae_capped125": mae(y_test_capped, test_out["pred_rul"]),
            "nasa_score_capped125": nasa_phm_score(y_test_capped, test_out["pred_rul"]),
            "rmse_raw": rmse(test_rul_raw, test_out["pred_rul"]),
            "nasa_score_raw": nasa_phm_score(test_rul_raw, test_out["pred_rul"]),
            "cqr80_coverage_capped": float(cov80_test),
            "cqr80_mean_width": float((test_out["cqr80_hi"] - test_out["cqr80_lo"]).mean()),
            "cqr90_coverage_capped": float(cov90_test),
            "cqr90_mean_width": float((test_out["cqr90_hi"] - test_out["cqr90_lo"]).mean()),
        },
        "unseen_sim_20units": {
            "rmse_capped125": rmse(sim_out["true_rul_capped"], sim_out["pred_rul"]),
            "mae_capped125": mae(sim_out["true_rul_capped"], sim_out["pred_rul"]),
            "cqr80_pooled_coverage_capped": float(cov80_sim_all),
            "cqr90_pooled_coverage_capped": float(cov90_sim_all),
            "cqr80_action_window": compute_unit_level_coverage(sim_out, "cqr80_lo", "cqr80_hi", action_win),
            "cqr90_action_window": compute_unit_level_coverage(sim_out, "cqr90_lo", "cqr90_hi", action_win),
            "mondrian_margins_80": mondrian_cqr80,
            "mondrian_margins_90": mondrian_cqr90,
            "mapie_global_cqr80_comparison": mapie_global_diag,
            "action_window_cycles": list(action_win),
        },
    }

    # Save artifacts
    sim_out.to_parquet(CACHE_DIR / "rul_sim_units.parquet", index=False)
    test_out.to_parquet(CACHE_DIR / "rul_test_last.parquet", index=False)
    (CACHE_DIR / "rul_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (PROC_DIR / "rul_split.json").write_text(
        json.dumps(
            {
                "train_units": u_train.tolist(),
                "calib_units": u_calib.tolist(),
                "sim_units": u_sim.tolist(),
                "active_sensors": active_sensors,
                "feature_names": list(X_train.columns),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (PROC_DIR / "rul_models.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    return metrics


if __name__ == "__main__":
    m = run_pipeline()
    print(json.dumps(m, indent=2))
