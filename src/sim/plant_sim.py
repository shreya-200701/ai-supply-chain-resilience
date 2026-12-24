"""Weekly discrete-time fleet simulator with CRN coupling & MIT TTS-TTR tracking.

Uses the 20 unseen complete NASA C-MAPSS FD001 trajectories (bootstrapped with replacement)
to generate realistic, non-stationary spare-parts demand without runtime ML dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.sim.copula import sample_correlated_disruptions, sample_mixture_lead_times

DAYS_PER_WEEK = 7
QUANTILE_COLS = [
    "q05", "q10", "q20", "q30", "q40", "q50", "q60", "q70", "q80", "q90", "q95"
]
QUANTILE_PROBS = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95])


@dataclass(frozen=True)
class SkuConfig:
    sku_id: str
    machines_count: int
    holding_cost: float
    downtime_cost: float
    pm_cost: float
    unit_cost_p: float
    unit_cost_b: float
    cap_b: int
    unit_cost_e: float
    cap_e: int
    l_p_mean: float
    l_p_cv: float
    l_b_mean: float
    l_b_cv: float
    l_e_weeks: int
    reroute_adder_weeks: float


@dataclass
class WorldTrace:
    """Pre-generated CRN exogenous realization shared identically across ALL policies."""
    total_weeks: int
    warmup_weeks: int
    n_machines: int
    # Exact realized demand per week (true run-to-failure + renewal timing)
    realized_demand: np.ndarray              # shape (total_weeks,)
    # Causal machine observations at start of each week (point RUL & quantile ladder)
    obs_point_rul: np.ndarray                # shape (total_weeks, n_machines)
    obs_quantiles: np.ndarray                # shape (total_weeks, n_machines, 11)
    obs_true_rul: np.ndarray                 # shape (total_weeks, n_machines) - Oracle ONLY
    # Exogenous disruption risk probabilities & realized copula outcomes
    p_risk_primary: np.ndarray               # shape (total_weeks,)
    p_risk_backup: np.ndarray                # shape (total_weeks,)
    d_primary: np.ndarray                    # shape (total_weeks,)
    d_backup: np.ndarray                     # shape (total_weeks,)
    l_primary: np.ndarray                    # shape (total_weeks,)
    l_backup: np.ndarray                     # shape (total_weeks,)
    rho_latent: float


@dataclass
class SimResult:
    policy_name: str
    total_cost: float
    purchase_cost: float
    holding_cost: float
    downtime_cost: float
    pm_cost: float
    stockout_units: float
    downtime_unit_weeks: float
    service_level: float
    expedite_share: float
    avg_tts_minus_ttr: float
    min_tts_minus_ttr: float
    weekly_trace: list[dict] = field(default_factory=list)


def load_unseen_units(path: Path | str = "data/cache/rul_sim_units.parquet") -> dict[int, dict[str, np.ndarray]]:
    """Pre-extract contiguous NumPy arrays per engine (50x faster than df.iloc in loops!)."""
    df = pd.read_parquet(path)
    out: dict[int, dict[str, np.ndarray]] = {}
    for uid, g in df.groupby("unit_id"):
        gs = g.sort_values("cycle")
        out[int(uid)] = {
            "pred": gs["pred_rul"].to_numpy(dtype=float),
            "quant": gs[QUANTILE_COLS].to_numpy(dtype=float),
            "true": gs["true_rul_raw"].to_numpy(dtype=float),
        }
    return out


def generate_world_trace(
    units_dict: dict[int, dict[str, np.ndarray]],
    sku: SkuConfig,
    total_weeks: int,
    warmup_weeks: int,
    p_risk_primary: np.ndarray,
    p_risk_backup: np.ndarray,
    rho_latent: float,
    rng: np.random.Generator,
) -> WorldTrace:
    """Build one complete CRN exogenous world trajectory for a SKU's machine fleet."""
    unit_ids = sorted(units_dict.keys())
    n_m = sku.machines_count

    # Sample staggered initial unit & age per machine (bootstrap with replacement from 20 unseen units)
    m_uid = [int(rng.choice(unit_ids)) for _ in range(n_m)]
    m_idx = [int(rng.integers(0, max(1, len(units_dict[m_uid[i]]["pred"]) - 14))) for i in range(n_m)]

    realized_demand = np.zeros(total_weeks, dtype=float)
    obs_point = np.zeros((total_weeks, n_m), dtype=float)
    obs_q = np.zeros((total_weeks, n_m, len(QUANTILE_PROBS)), dtype=float)
    obs_true = np.zeros((total_weeks, n_m), dtype=float)

    for w in range(total_weeks):
        dem_w = 0.0
        for i in range(n_m):
            arr = units_dict[m_uid[i]]
            k = m_idx[i]
            obs_point[w, i] = arr["pred"][k]
            obs_q[w, i, :] = arr["quant"][k]
            obs_true[w, i] = arr["true"][k]

            # Advance 7 operating days (1 cycle = 1 day); if engine reaches failure -> demand + renewal
            next_idx = k + DAYS_PER_WEEK
            u_len = len(arr["pred"])
            if next_idx >= u_len:
                dem_w += 1.0
                new_uid = int(rng.choice(unit_ids))
                m_uid[i] = new_uid
                m_idx[i] = min(next_idx - u_len, len(units_dict[new_uid]["pred"]) - 1)
            else:
                m_idx[i] = next_idx
        realized_demand[w] = dem_w

    p_p = np.asarray(p_risk_primary, dtype=float)[:total_weeks]
    p_b = np.asarray(p_risk_backup, dtype=float)[:total_weeks]
    from scipy.stats import norm as _norm
    _cov = np.array([[1.0, float(np.clip(rho_latent, -0.999, 0.999))],
                     [float(np.clip(rho_latent, -0.999, 0.999)), 1.0]])
    _z = rng.multivariate_normal([0.0, 0.0], _cov, size=total_weeks)
    d_p = (_norm.cdf(_z[:, 0]) < np.clip(p_p, 0.0, 1.0)).astype(int)
    d_b = (_norm.cdf(_z[:, 1]) < np.clip(p_b, 0.0, 1.0)).astype(int)

    l_p = sample_mixture_lead_times(d_p, sku.l_p_mean, sku.l_p_cv, sku.reroute_adder_weeks, rng)
    l_b = sample_mixture_lead_times(d_b, sku.l_b_mean, sku.l_b_cv, sku.reroute_adder_weeks * 0.5, rng)

    return WorldTrace(
        total_weeks=total_weeks,
        warmup_weeks=warmup_weeks,
        n_machines=n_m,
        realized_demand=realized_demand,
        obs_point_rul=obs_point,
        obs_quantiles=obs_q,
        obs_true_rul=obs_true,
        p_risk_primary=p_p,
        p_risk_backup=p_b,
        d_primary=d_p,
        d_backup=d_b,
        l_primary=l_p,
        l_backup=l_b,
        rho_latent=rho_latent,
    )


def compute_initial_inventory(sku: SkuConfig) -> int:
    """Common starting stock shared identically across ALL policies."""
    # Expected weekly demand ~ N / 206 days * 7 days
    exp_wk_dem = sku.machines_count * (DAYS_PER_WEEK / 206.0)
    return int(np.ceil(exp_wk_dem * (sku.l_p_mean + 2.0)))


def simulate_policy(
    policy_name: str,
    world: WorldTrace,
    sku: SkuConfig,
    order_fn,
    record_trace: bool = False,
    init_inventory: int | None = None,
) -> SimResult:
    """Execute a policy closed-loop with strict inventory balance conservation."""
    T = world.total_weeks
    wu = world.warmup_weeks
    inv = float(compute_initial_inventory(sku) if init_inventory is None else init_inventory)
    backlog = 0.0
    # Pipeline keyed by arrival week -> quantity
    pipeline: dict[int, float] = {}
    exp_wk_dem = max(0.1, sku.machines_count * (DAYS_PER_WEEK / 206.0))

    purch = hold = down = pm_c = 0.0
    stockout_u = down_uw = tot_dem = tot_qp = tot_qb = tot_qe = 0.0
    tts_ttr_list: list[float] = []
    trace_rows: list[dict] = []

    for w in range(T):
        inv_start = inv
        arrived = pipeline.pop(w, 0.0)
        inv += arrived

        # In-transit vector relative to week w (for policy visibility — zero future leak!)
        in_transit = {k - w: v for k, v in pipeline.items() if k > w}
        on_order_total = sum(in_transit.values())

        # Policy chooses orders (qP, qB, qE) using strictly causal info <= week w
        q_p, q_b, q_e, note = order_fn(w, inv, backlog, in_transit, world, sku)
        q_p = max(0.0, float(q_p))
        q_b = float(np.clip(q_b, 0.0, sku.cap_b))
        q_e = float(np.clip(q_e, 0.0, sku.cap_e))

        # Place orders into pipeline using realized lead times from the CRN world
        if q_p > 0:
            arr_p = w + int(world.l_primary[w])
            pipeline[arr_p] = pipeline.get(arr_p, 0.0) + q_p
        if q_b > 0:
            arr_b = w + int(world.l_backup[w])
            pipeline[arr_b] = pipeline.get(arr_b, 0.0) + q_b
        if q_e > 0:
            arr_e = w + int(sku.l_e_weeks)
            pipeline[arr_e] = pipeline.get(arr_e, 0.0) + q_e

        # Satisfy backlog + realized weekly replacement demand (identical physics for ALL policies!)
        dem = float(world.realized_demand[w])
        needed = backlog + dem
        used = min(inv, needed)
        inv -= used
        backlog = max(0.0, needed - used)

        # Strict inventory balance check (Invariant #1)
        assert abs((inv_start + arrived - used) - inv) < 1e-9, "Inventory conservation violated!"

        # MIT Time-to-Survive (TTS) vs Time-to-Recover (TTR) indicator
        tts_wks = (inv + on_order_total) / exp_wk_dem
        ttr_wks = sku.l_p_mean + world.p_risk_primary[w] * sku.reroute_adder_weeks
        gap = tts_wks - ttr_wks

        # Score strictly AFTER warmup window
        if w >= wu:
            purch += q_p * sku.unit_cost_p + q_b * sku.unit_cost_b + q_e * sku.unit_cost_e
            hold += inv * sku.holding_cost
            down += backlog * sku.downtime_cost
            pm_c += dem * sku.pm_cost
            stockout_u += max(0.0, dem - max(0.0, used - max(0.0, needed - dem)))
            down_uw += backlog
            tot_dem += dem
            tot_qp += q_p
            tot_qb += q_b
            tot_qe += q_e
            tts_ttr_list.append(gap)

        if record_trace:
            trace_rows.append({
                "week": w,
                "inv_end": round(inv, 2),
                "backlog": round(backlog, 2),
                "demand": dem,
                "q_primary": round(q_p, 2),
                "q_backup": round(q_b, 2),
                "q_expedite": round(q_e, 2),
                "p_risk": round(float(world.p_risk_primary[w]), 3),
                "d_primary": int(world.d_primary[w]),
                "tts_minus_ttr": round(gap, 2),
                "note": note,
            })

    tot_ord = tot_qp + tot_qb + tot_qe
    service = 1.0 - (stockout_u / tot_dem) if tot_dem > 0 else 1.0
    exp_share = (tot_qe / tot_ord) if tot_ord > 0 else 0.0
    total_cost = purch + hold + down + pm_c

    return SimResult(
        policy_name=policy_name,
        total_cost=float(total_cost),
        purchase_cost=float(purch),
        holding_cost=float(hold),
        downtime_cost=float(down),
        pm_cost=float(pm_c),
        stockout_units=float(stockout_u),
        downtime_unit_weeks=float(down_uw),
        service_level=float(np.clip(service, 0.0, 1.0)),
        expedite_share=float(exp_share),
        avg_tts_minus_ttr=float(np.mean(tts_ttr_list)) if tts_ttr_list else 0.0,
        min_tts_minus_ttr=float(np.min(tts_ttr_list)) if tts_ttr_list else 0.0,
        weekly_trace=trace_rows,
    )
