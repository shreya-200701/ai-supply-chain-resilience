"""Mandatory 5-invariant test suite for simulator, copula, risk layer, and CVaR LP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.opt.policies import (
    make_oracle_policy,
    make_p0_fixed_base_stock,
    make_p1_cqr_newsvendor,
    make_p1_point_rul_blind,
    make_p2_fixed_risk_aware,
    make_p2b_static_dual,
    make_p3_cvar,
)
from src.sim.copula import realized_joint_stats, sample_correlated_disruptions
from src.sim.plant_sim import (
    SkuConfig,
    generate_world_trace,
    load_unseen_units,
    simulate_policy,
)


def _sample_sku() -> SkuConfig:
    return SkuConfig(
        sku_id="SKU-A",
        machines_count=10,
        holding_cost=12.0,
        downtime_cost=420.0,
        pm_cost=40.0,
        unit_cost_p=100.0,
        unit_cost_b=122.0,
        cap_b=4,
        unit_cost_e=350.0,
        cap_e=3,
        l_p_mean=4.0,
        l_p_cv=0.15,
        l_b_mean=2.0,
        l_b_cv=0.12,
        l_e_weeks=1,
        reroute_adder_weeks=2.5,
    )


def test_invariant_1_and_3_inventory_bounds_and_caps():
    units = load_unseen_units()
    sku = _sample_sku()
    T, wu = 30, 4
    p_p = np.full(T, 0.35)
    p_b = np.full(T, 0.08)
    world = generate_world_trace(units, sku, T, wu, p_p, p_b, 0.3, np.random.default_rng(7))
    res = simulate_policy("P3", world, sku, make_p3_cvar(horizon_weeks=12, n_scenarios=40, seed=99), record_trace=True)
    for row in res.weekly_trace:
        assert row["inv_end"] >= -1e-9
        assert row["backlog"] >= -1e-9
        assert 0.0 <= row["q_primary"]
        assert 0.0 <= row["q_backup"] <= sku.cap_b + 1e-9
        assert 0.0 <= row["q_expedite"] <= sku.cap_e + 1e-9
    assert (world.l_primary >= 1).all() and (world.l_backup >= 1).all()


def test_invariant_2_strict_causality_in_p3():
    """Perturbing all future risk/RUL/lead times after week t leaves decisions <= t bit-identical."""
    units = load_unseen_units()
    sku = _sample_sku()
    T, wu, cut = 26, 4, 12
    p_p = np.concatenate([np.full(cut + 1, 0.15), np.full(T - cut - 1, 0.90)])
    p_b = np.full(T, 0.05)

    w_orig = generate_world_trace(units, sku, T, wu, p_p, p_b, 0.3, np.random.default_rng(42))
    w_pert = generate_world_trace(units, sku, T, wu, p_p, p_b, 0.3, np.random.default_rng(42))
    w_pert.p_risk_primary[cut + 1 :] = 0.01
    w_pert.obs_quantiles[cut + 1 :] = 125.0
    w_pert.obs_point_rul[cut + 1 :] = 125.0
    w_pert.l_primary[cut + 1 :] = 10

    r_orig = simulate_policy("P3", w_orig, sku, make_p3_cvar(horizon_weeks=12, n_scenarios=40, seed=123), record_trace=True)
    r_pert = simulate_policy("P3", w_pert, sku, make_p3_cvar(horizon_weeks=12, n_scenarios=40, seed=123), record_trace=True)

    for w in range(cut + 1):
        a, b = r_orig.weekly_trace[w], r_pert.weekly_trace[w]
        assert a["q_primary"] == b["q_primary"]
        assert a["q_backup"] == b["q_backup"]
        assert a["q_expedite"] == b["q_expedite"]


def test_invariant_4_oracle_dominates_every_policy_on_crn():
    """Oracle exact LP must achieve <= cost of EVERY policy on EVERY CRN replication."""
    units = load_unseen_units()
    sku = _sample_sku()
    T, wu = 32, 4
    p_p = np.concatenate([np.full(10, 0.05), np.full(12, 0.85), np.full(10, 0.15)])
    p_b = np.full(T, 0.05)

    for rep in range(10):
        world = generate_world_trace(units, sku, T, wu, p_p, p_b, 0.3, np.random.default_rng(100 + rep))
        oracle_res = simulate_policy("Oracle", world, sku, make_oracle_policy(world, sku))
        for name, fn in [
            ("P0", make_p0_fixed_base_stock()),
            ("P1", make_p1_point_rul_blind()),
            ("P1-CQR", make_p1_cqr_newsvendor()),
            ("P2", make_p2_fixed_risk_aware()),
            ("P2b", make_p2b_static_dual(0.7)),
            ("P3", make_p3_cvar(horizon_weeks=12, n_scenarios=40, seed=500 + rep)),
        ]:
            r = simulate_policy(name, world, sku, fn)
            assert oracle_res.total_cost <= r.total_cost + 1e-4, (
                f"Oracle ({oracle_res.total_cost:.2f}) > {name} ({r.total_cost:.2f}) on rep {rep}!"
            )


def test_invariant_5_copula_marginal_invariance_and_monotonic_joint_risk():
    """Marginals stay invariant across rho_latent while P(D_B=1|D_P=1) increases monotonically."""
    p_p, p_b = 0.30, 0.15
    n = 40000
    cond_probs = []
    for rho in (0.0, 0.3, 0.6, 0.9):
        dp, db = sample_correlated_disruptions(p_p, p_b, rho, n, np.random.default_rng(2026))
        st = realized_joint_stats(dp, db)
        assert abs(st["p_primary_realized"] - p_p) < 0.015
        assert abs(st["p_backup_realized"] - p_b) < 0.012
        cond_probs.append(st["p_backup_given_primary"])
    assert all(cond_probs[i] < cond_probs[i + 1] for i in range(len(cond_probs) - 1)), (
        f"Expected strictly rising P(D_B|D_P), got {cond_probs}"
    )


def test_risk_pipeline_artifacts_and_embargo():
    metrics = json.loads(Path("data/cache/risk_metrics.json").read_text(encoding="utf-8"))
    assert metrics["splits"]["embargo_1_days"] >= 14
    assert metrics["splits"]["embargo_2_days"] >= 14
    preds = pd.read_parquet("data/cache/risk_predictions.parquet")
    assert preds["p_disrupted"].between(0.0, 1.0).all()
    assert preds.isna().sum().sum() == 0
    assert "chokepoint6" in set(preds["portid"])
