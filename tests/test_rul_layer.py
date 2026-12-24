"""Tests for C-MAPSS FD001 RUL layer: split hygiene, strict causality, monotonicity."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.rul.features import build_causal_features, load_cmapss_fd001
from src.rul.train_cqr import QUANTILE_LADDER, predict_bundle

CACHE_DIR = Path("data/cache")
PROC_DIR = Path("data/processed")


def test_disjoint_60_20_20_unit_split():
    split = json.loads((PROC_DIR / "rul_split.json").read_text(encoding="utf-8"))
    tr, cal, sim = set(split["train_units"]), set(split["calib_units"]), set(split["sim_units"])
    assert len(tr) == 60 and len(cal) == 20 and len(sim) == 20
    assert tr.isdisjoint(cal) and tr.isdisjoint(sim) and cal.isdisjoint(sim)
    assert tr | cal | sim == set(range(1, 101))


def test_strict_causality_perturbing_future_cycles():
    """Perturbing all sensor readings after cycle t must leave predictions at <= t bit-identical."""
    split = json.loads((PROC_DIR / "rul_split.json").read_text(encoding="utf-8"))
    with (PROC_DIR / "rul_models.pkl").open("rb") as f:
        bundle = pickle.load(f)

    train_all, _, _ = load_cmapss_fd001()
    uid = split["sim_units"][0]
    unit_orig = train_all[train_all["unit_id"] == uid].sort_values("cycle").reset_index(drop=True)
    cutoff = len(unit_orig) // 2

    unit_pert = unit_orig.copy()
    sensor_cols = bundle["active_sensors"]
    unit_pert.loc[unit_pert["cycle"] > cutoff, sensor_cols] += 999.0

    X_orig = build_causal_features(unit_orig, sensor_cols)
    X_pert = build_causal_features(unit_pert, sensor_cols)

    mask = unit_orig["cycle"] <= cutoff
    pd.testing.assert_frame_equal(X_orig.loc[mask], X_pert.loc[mask])

    p_orig = predict_bundle(bundle, X_orig.loc[mask])
    p_pert = predict_bundle(bundle, X_pert.loc[mask])
    pd.testing.assert_frame_equal(p_orig, p_pert)


def test_sim_cache_bounds_and_quantile_monotonicity():
    sim = pd.read_parquet(CACHE_DIR / "rul_sim_units.parquet")
    assert sim["unit_id"].nunique() == 20
    assert sim.isna().sum().sum() == 0

    q_cols = [f"q{int(round(q * 100)):02d}" for q in QUANTILE_LADDER]
    q_vals = sim[q_cols].to_numpy()
    assert np.all(q_vals >= 0.0) and np.all(q_vals <= 125.0)
    assert np.all(np.diff(q_vals, axis=1) >= -1e-12), "Quantile crossing detected!"

    assert (sim["cqr90_lo"] <= sim["cqr80_lo"] + 1e-12).all()
    assert (sim["cqr80_lo"] <= sim["cqr80_hi"] + 1e-12).all()
    assert (sim["cqr80_hi"] <= sim["cqr90_hi"] + 1e-12).all()


def test_official_test_metrics_reasonable():
    metrics = json.loads((CACHE_DIR / "rul_metrics.json").read_text(encoding="utf-8"))
    t = metrics["official_test_fd001"]
    s = metrics["unseen_sim_20units"]
    assert t["n_units"] == 100
    assert 8.0 <= t["rmse_capped125"] <= 30.0
    assert 0.65 <= t["cqr80_coverage_capped"] <= 0.99
    assert 0.75 <= t["cqr90_coverage_capped"] <= 1.00
    # Guard against both plateau saturation (width ~92) AND global-CQR dilution (cov ~0.61)
    assert s["cqr80_action_window"]["mean_width_cycles"] < 55.0
    assert s["cqr90_action_window"]["mean_width_cycles"] < 65.0
    assert s["cqr80_action_window"]["pooled_coverage"] >= 0.75
    assert s["cqr90_action_window"]["pooled_coverage"] >= 0.85
