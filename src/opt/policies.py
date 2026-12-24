"""All comparison policies sharing identical physical plant & stockout mechanics.

Policies:
  P0          : Fixed-schedule base-stock, single-source Primary
  P1          : Point RUL PdM, supply-blind (assumes nominal mean lead time)
  P1-CQR      : Newsvendor critical-ratio CQR quantile (NO CVaR double-counting!)
  P2          : Fixed schedule, risk-aware buffer + backup trigger
  P2b         : Point RUL + tuned static dual-source split (frozen from calibration regime)
  P3-fixed    : Full CQR dist. + CVaR95 LP with fixed Primary/Backup split
  P3          : Proposed — full CQR dist. + mixture risk + dynamic 3-lever split + CVaR95 LP
  Oracle      : Exact deterministic full-horizon LP with perfect foresight
  Ablations   : P3-no-risk, P3-shuffled-risk, P3-no-CVaR, P3-no-backup, P3-point-RUL
"""

from __future__ import annotations

import numpy as np

from src.opt.cvar_optimizer import (
    make_p3_scenarios,
    solve_cvar_lp,
    solve_oracle_full_horizon,
)
from src.sim.plant_sim import (
    DAYS_PER_WEEK,
    QUANTILE_PROBS,
    SkuConfig,
    WorldTrace,
    compute_initial_inventory,
)


def _expected_weekly_demand(sku: SkuConfig) -> float:
    return sku.machines_count * (DAYS_PER_WEEK / 206.0)


def _rul_expected_demand(ruls: np.ndarray, lookahead_weeks: float) -> float:
    return float(np.sum(ruls <= lookahead_weeks * DAYS_PER_WEEK))


def make_p0_fixed_base_stock():
    def fn(w, inv, backlog, in_transit, world: WorldTrace, sku: SkuConfig):
        mu = _expected_weekly_demand(sku)
        ip = inv - backlog + sum(in_transit.values())
        target = mu * (sku.l_p_mean + 2.5)
        q_p = max(0.0, target - ip)
        q_e = min(float(sku.cap_e), backlog) if backlog > 0 else 0.0
        return q_p, 0.0, q_e, "P0 base-stock"
    return fn


def make_p1_point_rul_blind():
    def fn(w, inv, backlog, in_transit, world: WorldTrace, sku: SkuConfig):
        ip = inv - backlog + sum(in_transit.values())
        need = _rul_expected_demand(world.obs_point_rul[w], sku.l_p_mean + 1.0)
        target = need + 1.0  # modest 1-unit operational buffer
        q_p = max(0.0, target - ip)
        q_e = min(float(sku.cap_e), backlog) if backlog > 0 else 0.0
        return q_p, 0.0, q_e, "P1 point-RUL blind"
    return fn


def make_p1_cqr_newsvendor():
    """Single-stage Newsvendor heuristic: maps CR = c_down/(c_down+c_hold) to CQR lower RUL quantile."""
    def fn(w, inv, backlog, in_transit, world: WorldTrace, sku: SkuConfig):
        cr = sku.downtime_cost / (sku.downtime_cost + sku.holding_cost)
        # Critical ratio high -> use conservative LOWER tail RUL quantile (1 - CR)
        q_level = float(np.clip(1.0 - cr, 0.05, 0.50))
        ruls_q = np.array([
            np.interp(q_level, QUANTILE_PROBS, world.obs_quantiles[w, i])
            for i in range(world.n_machines)
        ])
        ip = inv - backlog + sum(in_transit.values())
        need = _rul_expected_demand(ruls_q, sku.l_p_mean + 1.0)
        q_p = max(0.0, need - ip)
        q_e = min(float(sku.cap_e), backlog) if backlog > 0 else 0.0
        return q_p, 0.0, q_e, f"P1-CQR Newsvendor q*={q_level:.2f}"
    return fn


def make_p2_fixed_risk_aware():
    def fn(w, inv, backlog, in_transit, world: WorldTrace, sku: SkuConfig):
        mu = _expected_weekly_demand(sku)
        p = float(world.p_risk_primary[w])
        eff_lt = sku.l_p_mean + p * sku.reroute_adder_weeks
        ip = inv - backlog + sum(in_transit.values())
        target = mu * (eff_lt + 2.5)
        tot = max(0.0, target - ip)
        # Shift fraction to backup proportional to disruption probability
        b_share = float(np.clip(p * 0.8, 0.0, 0.6))
        q_b = min(float(sku.cap_b), tot * b_share)
        q_p = max(0.0, tot - q_b)
        q_e = min(float(sku.cap_e), backlog) if backlog > 0 else 0.0
        return q_p, q_b, q_e, f"P2 risk-buffer p={p:.2f}"
    return fn


def make_p2b_static_dual(primary_share: float = 0.7):
    sp = float(primary_share)
    def fn(w, inv, backlog, in_transit, world: WorldTrace, sku: SkuConfig):
        ip = inv - backlog + sum(in_transit.values())
        eff_lt = sp * sku.l_p_mean + (1.0 - sp) * sku.l_b_mean
        need = _rul_expected_demand(world.obs_point_rul[w], eff_lt + 1.5)
        tot = max(0.0, need + 1.0 - ip)
        q_b = min(float(sku.cap_b), tot * (1.0 - sp))
        q_p = max(0.0, tot - q_b)
        q_e = min(float(sku.cap_e), backlog) if backlog > 0 else 0.0
        return q_p, q_b, q_e, f"P2b static {int(sp*100)}/{int((1-sp)*100)}"
    return fn


def make_p3_cvar(
    horizon_weeks: int = 12,
    n_scenarios: int = 60,
    cvar_alpha: float = 0.95,
    risk_lambda: float = 0.5,
    use_risk_signal: bool = True,
    shuffled_p_seq: np.ndarray | None = None,
    fixed_primary_share: float | None = None,
    allow_backup: bool = True,
    use_point_rul: bool = False,
    seed: int = 12345,
):
    rng_box = {"rng": np.random.default_rng(seed)}

    def fn(w, inv, backlog, in_transit, world: WorldTrace, sku: SkuConfig):
        p_ovr = float(shuffled_p_seq[w]) if shuffled_p_seq is not None else None
        dem_s, lp_s, lb_s = make_p3_scenarios(
            w,
            world,
            sku,
            horizon_weeks=horizon_weeks,
            n_scenarios=n_scenarios,
            rng=rng_box["rng"],
            use_risk_signal=use_risk_signal,
            p_override=p_ovr,
            use_point_rul=use_point_rul,
        )
        q_p, q_b, q_e = solve_cvar_lp(
            init_inv=inv,
            init_backlog=backlog,
            in_transit=in_transit,
            demand_scen=dem_s,
            l_p_scen=lp_s,
            l_b_scen=lb_s,
            sku=sku,
            cvar_alpha=cvar_alpha,
            risk_lambda=risk_lambda,
            fixed_primary_share=fixed_primary_share,
            allow_backup=allow_backup,
        )
        tot = q_p + q_b + q_e
        b_pct = (100.0 * q_b / tot) if tot > 0 else 0.0
        p_shown = p_ovr if p_ovr is not None else (float(world.p_risk_primary[w]) if use_risk_signal else 0.12)
        min_q10 = float(np.min(world.obs_quantiles[w, :, 1]))
        note = (
            f"p_disr={p_shown:.2f}, min_RUL_q10={min_q10:.0f}d -> "
            f"ordered P={q_p:.1f}, B={q_b:.1f} ({b_pct:.0f}%), E={q_e:.1f}"
        )
        return q_p, q_b, q_e, note

    return fn


def make_oracle_policy(world: WorldTrace, sku: SkuConfig, init_inventory: float | None = None):
    init_inv = compute_initial_inventory(sku) if init_inventory is None else init_inventory
    qp_opt, qb_opt, qe_opt = solve_oracle_full_horizon(world, sku, init_inv)

    def fn(w, inv, backlog, in_transit, world_: WorldTrace, sku_: SkuConfig):
        return float(qp_opt[w]), float(qb_opt[w]), float(qe_opt[w]), "Oracle exact LP"

    return fn
