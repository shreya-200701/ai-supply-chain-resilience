"""Run full CRN experiment suite, ablations, rho copula sweep, and 2D sensitivity heatmap.

Writes lightweight locked tables into data/cache/ for both the report figures
and the Streamlit Community Cloud live demo.

Run from repo root:
    python -m src.eval.run_experiments
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.opt.policies import (
    make_oracle_policy,
    make_p0_fixed_base_stock,
    make_p1_cqr_newsvendor,
    make_p1_point_rul_blind,
    make_p2_fixed_risk_aware,
    make_p2b_static_dual,
    make_p3_cvar,
)
from src.sim.copula import realized_joint_stats
from src.sim.plant_sim import (
    SkuConfig,
    WorldTrace,
    generate_world_trace,
    load_unseen_units,
    simulate_policy,
)

CACHE_DIR = Path("data/cache")
BOM_PATH = Path("configs/plant_bom.yaml")


def cvar(x: np.ndarray, alpha: float = 0.95) -> float:
    arr = np.asarray(x, dtype=float)
    q = np.quantile(arr, alpha)
    tail = arr[arr >= q]
    return float(np.mean(tail)) if len(tail) else float(q)


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    stat_fn,
    n_boot: int = 1500,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for stat_fn(a) - stat_fn(b) across CRN replications."""
    rng = np.random.default_rng(seed)
    n = len(a)
    point = float(stat_fn(a) - stat_fn(b))
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = stat_fn(a[idx]) - stat_fn(b[idx])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return point, float(lo), float(hi)


def build_sku_from_cfg(cfg: dict, sku_idx: int = 0, reroute_adder: float = 2.5, dt_mult: float = 1.0) -> SkuConfig:
    s = cfg["skus"][sku_idx]
    lt = cfg["lead_times_weeks"]
    up = float(s["unit_cost_primary"])
    return SkuConfig(
        sku_id=s["id"],
        machines_count=int(s["machines_count"]),
        holding_cost=float(s["holding_cost_per_unit_week"]),
        downtime_cost=float(s["downtime_cost_per_unit_week"]) * dt_mult,
        pm_cost=float(s["pm_cost_per_event"]),
        unit_cost_p=up,
        unit_cost_b=up * (1.0 + float(s["backup_unit_premium_pct"])),
        cap_b=int(s["backup_capacity_per_week"]),
        unit_cost_e=up * float(s["expedite_unit_multiplier"]),
        cap_e=int(s["expedite_capacity_per_week"]),
        l_p_mean=float(lt["primary_normal_mean"]),
        l_p_cv=float(lt["primary_normal_cv"]),
        l_b_mean=float(lt["backup_normal_mean"]),
        l_b_cv=float(lt["backup_normal_cv"]),
        l_e_weeks=int(lt["expedite_lag_lp"]),
        reroute_adder_weeks=float(reroute_adder),
    )


def _pad_or_slice(arr: np.ndarray, total_weeks: int, fill_head: float = 0.05) -> np.ndarray:
    if len(arr) >= total_weeks:
        return arr[:total_weeks].astype(float)
    pad = np.full(total_weeks - len(arr), fill_head, dtype=float)
    return np.concatenate([pad, arr.astype(float)])


def build_scenarios(risk_preds: pd.DataFrame, total_weeks: int, warmup_weeks: int, cfg: dict) -> dict[str, dict]:
    adders = cfg["lead_times_weeks"]["reroute_adder_weeks_default"]

    def _lane_probs(pid: str, start: str, end: str) -> np.ndarray:
        sub = risk_preds[
            (risk_preds["portid"] == pid)
            & (risk_preds["week_start"] >= start)
            & (risk_preds["week_start"] <= end)
        ].sort_values("week_start")
        return _pad_or_slice(sub["p_disrupted"].to_numpy(), total_weeks, fill_head=0.04)

    p_red = _lane_probs("chokepoint4", "2023-09-01", "2024-12-31")
    p_pan = _lane_probs("chokepoint2", "2023-04-01", "2024-08-31")
    p_hor = _lane_probs("chokepoint6", "2025-12-01", "2026-12-20")

    # Stress-only: Ever Given 2021 (unwarned acute spike — p_risk stays low until hit!)
    p_ever = np.full(total_weeks, 0.04, dtype=float)
    p_ever[warmup_weeks + 12 : warmup_weeks + 14] = 0.90  # Reactive awareness ONLY after blockage starts
    ever_forced_d = np.zeros(total_weeks, dtype=int)
    ever_forced_d[warmup_weeks + 12 : warmup_weeks + 15] = 1

    # Calm control: 2019 normal baseline (low background risk)
    p_calm = np.full(total_weeks, 0.04, dtype=float)

    return {
        "red_sea": {
            "label": "Red Sea / Bab el-Mandeb (2023–24)",
            "p_primary": p_red,
            "p_backup": p_red * 0.20,
            "reroute_adder": float(adders["red_sea"]),
            "forced_d_p": None,
            "role": "core_backtest",
        },
        "panama_drought": {
            "label": "Panama Canal Drought (2023–24)",
            "p_primary": p_pan,
            "p_backup": p_pan * 0.15,
            "reroute_adder": float(adders["panama"]),
            "forced_d_p": None,
            "role": "core_backtest",
        },
        "hormuz_2026": {
            "label": "Strait of Hormuz (2026 Held-Out)",
            "p_primary": p_hor,
            "p_backup": p_hor * 0.15,
            "reroute_adder": float(adders["hormuz"]),
            "forced_d_p": None,
            "role": "held_out_final_test",
        },
        "ever_given_2021": {
            "label": "Ever Given / Suez (Stress-Only)",
            "p_primary": p_ever,
            "p_backup": np.full(total_weeks, 0.03),
            "reroute_adder": float(adders["ever_given_stress"]),
            "forced_d_p": ever_forced_d,
            "role": "stress_only",
        },
        "calm_2019": {
            "label": "Calm Baseline (2019 Control)",
            "p_primary": p_calm,
            "p_backup": np.full(total_weeks, 0.02),
            "reroute_adder": float(adders["red_sea"]),
            "forced_d_p": np.zeros(total_weeks, dtype=int),
            "role": "calm_control",
        },
    }


def make_worlds(
    units: dict,
    sku: SkuConfig,
    scen: dict,
    total_weeks: int,
    warmup_weeks: int,
    n_reps: int,
    rho_latent: float,
    base_seed: int,
) -> list[WorldTrace]:
    worlds = []
    for r in range(n_reps):
        wt = generate_world_trace(
            units,
            sku,
            total_weeks,
            warmup_weeks,
            scen["p_primary"],
            scen["p_backup"],
            rho_latent,
            np.random.default_rng(base_seed + r),
        )
        if scen["forced_d_p"] is not None:
            wt.d_primary = scen["forced_d_p"].copy()
            # Re-draw lead time consistent with forced disruption indicator
            from src.sim.copula import sample_mixture_lead_times
            wt.l_primary = sample_mixture_lead_times(
                wt.d_primary, sku.l_p_mean, sku.l_p_cv, sku.reroute_adder_weeks,
                np.random.default_rng(base_seed + 90_000 + r),
            )
        worlds.append(wt)
    return worlds


def tune_p2b_split_on_calibration_regime(units: dict, cfg: dict) -> dict:
    """Tune P2b static split STRICTLY on a synthetic pre-test calibration regime (zero test leakage!)."""
    total_w = int(cfg["simulation"]["warmup_weeks"]) + int(cfg["simulation"]["eval_weeks"])
    wu = int(cfg["simulation"]["warmup_weeks"])
    sku = build_sku_from_cfg(cfg, sku_idx=0, reroute_adder=2.5)
    # Training-year empirical background rate (~10% disruption weeks)
    cal_scen = {
        "p_primary": np.full(total_w, 0.12),
        "p_backup": np.full(total_w, 0.03),
        "forced_d_p": None,
    }
    worlds = make_worlds(units, sku, cal_scen, total_w, wu, n_reps=80, rho_latent=0.3, base_seed=777_000)

    grid = cfg["optimizer"]["p2b_static_split_grid"]
    scores = []
    for sp in grid:
        costs = np.array([simulate_policy("P2b", wt, sku, make_p2b_static_dual(float(sp))).total_cost for wt in worlds])
        obj = 0.5 * float(costs.mean()) + 0.5 * cvar(costs, 0.95)
        scores.append({"primary_share": float(sp), "mean_cost": float(costs.mean()), "cvar95": cvar(costs, 0.95), "score": obj})
    best = min(scores, key=lambda d: d["score"])
    return {"best_primary_share": best["primary_share"], "grid_results": scores}


def _summarize(name: str, results: list) -> dict:
    costs = np.array([r.total_cost for r in results])
    downs = np.array([r.downtime_unit_weeks for r in results])
    stocks = np.array([r.stockout_units for r in results])
    svcs = np.array([r.service_level for r in results])
    exps = np.array([r.expedite_share for r in results])
    gaps = np.array([r.avg_tts_minus_ttr for r in results])
    return {
        "policy": name,
        "mean_cost": float(costs.mean()),
        "std_cost": float(costs.std(ddof=1)),
        "cvar95_cost": cvar(costs, 0.95),
        "mean_downtime_uw": float(downs.mean()),
        "mean_stockouts": float(stocks.mean()),
        "mean_service_level": float(svcs.mean()),
        "mean_expedite_share": float(exps.mean()),
        "avg_tts_minus_ttr": float(gaps.mean()),
    }


def _sim_worker(args: tuple) -> dict:
    """Top-level picklable worker for multi-core CRN policy simulation."""
    policy_name, world, sku, kwargs, record_trace = args
    if policy_name == "P0":
        fn = make_p0_fixed_base_stock()
    elif policy_name == "P1":
        fn = make_p1_point_rul_blind()
    elif policy_name == "P1-CQR":
        fn = make_p1_cqr_newsvendor()
    elif policy_name == "P2":
        fn = make_p2_fixed_risk_aware()
    elif policy_name == "P2b":
        fn = make_p2b_static_dual(kwargs["primary_share"])
    elif policy_name == "Oracle":
        fn = make_oracle_policy(world, sku)
    else:
        fn = make_p3_cvar(**kwargs)
    res = simulate_policy(policy_name, world, sku, fn, record_trace=record_trace)
    return {
        "result": res,
    }


def _run_batch(ex: ProcessPoolExecutor, jobs: list[tuple]) -> list:
    if len(jobs) <= 4 or jobs[0][0] in ("P0", "P1", "P1-CQR", "P2", "P2b", "Oracle"):
        return [_sim_worker(j)["result"] for j in jobs]
    return [out["result"] for out in ex.map(_sim_worker, jobs, chunksize=2)]


def run_all_experiments(
    n_reps: int = 60,
    n_scen_lp: int = 40,
    n_reps_abl: int = 40,
    n_reps_rho: int = 40,
    n_reps_heat: int = 25,
    max_workers: int = 6,
) -> dict:
    """Execute full parallel CRN benchmark suite across 6 CPU cores."""
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(BOM_PATH.read_text(encoding="utf-8"))
    units = load_unseen_units()
    risk_preds = pd.read_parquet(CACHE_DIR / "risk_predictions.parquet")

    wu = int(cfg["simulation"]["warmup_weeks"])
    ev = int(cfg["simulation"]["eval_weeks"])
    total_w = wu + ev
    H = int(cfg["simulation"]["horizon_weeks"])
    base_seed = int(cfg["simulation"]["base_seed"])
    lam = float(cfg["optimizer"]["risk_aversion_lambda"])
    alpha = float(cfg["optimizer"]["cvar_alpha"])

    # 1. Tune P2b strictly on pre-test calibration regime (frozen afterwards!)
    p2b_cal = tune_p2b_split_on_calibration_regime(units, cfg)
    best_sp = p2b_cal["best_primary_share"]
    print(f"[1/4] P2b calibrated (frozen) primary share = {best_sp:.2f} ({time.time()-t0:.1f}s)", flush=True)

    scenarios = build_scenarios(risk_preds, total_w, wu, cfg)
    main_rows = []
    ci_rows = []
    ablation_rows = []

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        # 2. Main CRN comparison across ALL 5 scenarios
        for s_idx, (sid, scen) in enumerate(scenarios.items()):
            sku = build_sku_from_cfg(cfg, sku_idx=0, reroute_adder=scen["reroute_adder"])
            worlds = make_worlds(units, sku, scen, total_w, wu, n_reps, rho_latent=0.3, base_seed=base_seed + 10_000 * s_idx)

            policy_jobs: dict[str, list[tuple]] = {
                "P0": [("P0", wt, sku, {}, False) for wt in worlds],
                "P1": [("P1", wt, sku, {}, False) for wt in worlds],
                "P1-CQR": [("P1-CQR", wt, sku, {}, False) for wt in worlds],
                "P2": [("P2", wt, sku, {}, False) for wt in worlds],
                "P2b": [("P2b", wt, sku, {"primary_share": best_sp}, False) for wt in worlds],
                "P3-fixed": [
                    ("P3-fixed", wt, sku, dict(horizon_weeks=H, n_scenarios=n_scen_lp, cvar_alpha=alpha, risk_lambda=lam, fixed_primary_share=best_sp, seed=5000 + r), False)
                    for r, wt in enumerate(worlds)
                ],
                "P3": [
                    ("P3", wt, sku, dict(horizon_weeks=H, n_scenarios=n_scen_lp, cvar_alpha=alpha, risk_lambda=lam, seed=5000 + r), r == 0 and sid in ("red_sea", "hormuz_2026"))
                    for r, wt in enumerate(worlds)
                ],
                "Oracle": [("Oracle", wt, sku, {}, False) for wt in worlds],
            }

            cost_map: dict[str, np.ndarray] = {}
            for pname, jobs in policy_jobs.items():
                res_list = _run_batch(ex, jobs)
                row = _summarize(pname, res_list)
                row["scenario"] = sid
                row["scenario_label"] = scen["label"]
                row["role"] = scen["role"]
                main_rows.append(row)
                cost_map[pname] = np.array([res.total_cost for res in res_list])
                if pname == "P3" and sid in ("red_sea", "hormuz_2026") and res_list[0].weekly_trace:
                    pd.DataFrame(res_list[0].weekly_trace).to_csv(
                        CACHE_DIR / f"sample_trace_{sid}.csv", index=False
                    )

            dm, dm_lo, dm_hi = paired_bootstrap_ci(cost_map["P3"], cost_map["P2b"], np.mean, seed=100 + s_idx)
            dc, dc_lo, dc_hi = paired_bootstrap_ci(cost_map["P3"], cost_map["P2b"], lambda x: cvar(x, 0.95), seed=200 + s_idx)
            base_cvar = cvar(cost_map["P2b"], 0.95)
            base_mean = float(cost_map["P2b"].mean())
            ci_rows.append({
                "scenario": sid,
                "scenario_label": scen["label"],
                "role": scen["role"],
                "p2b_mean": base_mean,
                "p3_mean": float(cost_map["P3"].mean()),
                "delta_mean": dm, "delta_mean_lo": dm_lo, "delta_mean_hi": dm_hi,
                "delta_mean_pct": 100.0 * dm / base_mean,
                "p2b_cvar95": base_cvar,
                "p3_cvar95": cvar(cost_map["P3"], 0.95),
                "delta_cvar95": dc, "delta_cvar95_lo": dc_lo, "delta_cvar95_hi": dc_hi,
                "delta_cvar95_pct": 100.0 * dc / base_cvar,
            })

            if sid in ("red_sea", "hormuz_2026"):
                rng_shuf = np.random.default_rng(999 + s_idx)
                shuf_p = rng_shuf.permutation(scen["p_primary"])
                aw = worlds[:n_reps_abl]
                full_costs = cost_map["P3"][:n_reps_abl]
                ablation_rows.append({
                    "scenario": sid, "variant": "P3 (Full)",
                    "mean_cost": float(full_costs.mean()), "cvar95_cost": cvar(full_costs, 0.95),
                    "delta_cvar95_vs_full": 0.0, "delta_lo": 0.0, "delta_hi": 0.0,
                })
                abl_specs = {
                    "P3-no-risk (static 0.12)": dict(use_risk_signal=False),
                    "P3-shuffled-risk": dict(shuffled_p_seq=shuf_p),
                    "P3-no-CVaR (lambda=0)": dict(risk_lambda=0.0),
                    "P3-fixed-split": dict(fixed_primary_share=best_sp),
                    "P3-no-backup": dict(allow_backup=False),
                    "P3-point-RUL": dict(use_point_rul=True),
                }
                for aname, extra in abl_specs.items():
                    ajobs = [
                        (aname, wt, sku, dict(horizon_weeks=H, n_scenarios=n_scen_lp, cvar_alpha=alpha, risk_lambda=extra.get("risk_lambda", lam), **{k: v for k, v in extra.items() if k != "risk_lambda"}, seed=5000 + r), False)
                        for r, wt in enumerate(aw)
                    ]
                    res_a = _run_batch(ex, ajobs)
                    ac = np.array([res.total_cost for res in res_a])
                    d_c, d_lo, d_hi = paired_bootstrap_ci(ac, full_costs, lambda x: cvar(x, 0.95), seed=300)
                    ablation_rows.append({
                        "scenario": sid, "variant": aname,
                        "mean_cost": float(ac.mean()), "cvar95_cost": cvar(ac, 0.95),
                        "delta_cvar95_vs_full": d_c, "delta_lo": d_lo, "delta_hi": d_hi,
                    })
            print(f"  scenario={sid:16s} | P2b CVaR={base_cvar:,.0f} | P3 CVaR={cvar(cost_map['P3'],0.95):,.0f} | diff={100*dc/base_cvar:+.1f}% ({time.time()-t0:.1f}s)", flush=True)

        # 3. Gaussian copula rho_latent sweep on Red Sea (constant marginals!)
        print("[3/4] Running Gaussian copula rho sweep...", flush=True)
        rho_rows = []
        rs_scen = scenarios["red_sea"]
        sku_rs = build_sku_from_cfg(cfg, sku_idx=0, reroute_adder=rs_scen["reroute_adder"])
        for rho in cfg["copula"]["rho_latent_grid"]:
            worlds_r = make_worlds(units, sku_rs, rs_scen, total_w, wu, n_reps=n_reps_rho, rho_latent=float(rho), base_seed=base_seed + 50_000)
            dp_all = np.concatenate([w.d_primary[wu:] for w in worlds_r])
            db_all = np.concatenate([w.d_backup[wu:] for w in worlds_r])
            jstats = realized_joint_stats(dp_all, db_all)
            for pname, jobs in [
                ("P1", [("P1", wt, sku_rs, {}, False) for wt in worlds_r]),
                ("P2b", [("P2b", wt, sku_rs, {"primary_share": best_sp}, False) for wt in worlds_r]),
                ("P3", [("P3", wt, sku_rs, dict(horizon_weeks=H, n_scenarios=n_scen_lp, cvar_alpha=alpha, risk_lambda=lam, seed=8000 + r), False) for r, wt in enumerate(worlds_r)]),
            ]:
                res_r = _run_batch(ex, jobs)
                cs = np.array([res.total_cost for res in res_r])
                rho_rows.append({
                    "rho_latent": float(rho), "policy": pname,
                    "mean_cost": float(cs.mean()), "cvar95_cost": cvar(cs, 0.95), **jstats,
                })

        # 4. 2D sensitivity heatmap: reroute adder (wks) x downtime/holding ratio
        print("[4/4] Running 2D sensitivity heatmap...", flush=True)
        heat_rows = []
        for add_w in (1.5, 2.5, 3.5, 4.5):
            for dt_ratio in (15, 25, 35, 50):
                dt_mult = dt_ratio / 35.0
                sku_h = build_sku_from_cfg(cfg, sku_idx=0, reroute_adder=add_w, dt_mult=dt_mult)
                worlds_h = make_worlds(units, sku_h, rs_scen, total_w, wu, n_reps=n_reps_heat, rho_latent=0.3, base_seed=base_seed + 80_000)
                c_p2b = np.array([simulate_policy("P2b", wt, sku_h, make_p2b_static_dual(best_sp)).total_cost for wt in worlds_h])
                hjobs = [("P3", wt, sku_h, dict(horizon_weeks=H, n_scenarios=24, cvar_alpha=alpha, risk_lambda=lam, seed=9000 + r), False) for r, wt in enumerate(worlds_h)]
                c_p3 = np.array([res.total_cost for res in _run_batch(ex, hjobs)])
                heat_rows.append({
                    "reroute_adder_weeks": add_w,
                    "downtime_holding_ratio": dt_ratio,
                    "p2b_cvar95": cvar(c_p2b, 0.95),
                    "p3_cvar95": cvar(c_p3, 0.95),
                    "cvar95_reduction_pct": 100.0 * (cvar(c_p2b, 0.95) - cvar(c_p3, 0.95)) / cvar(c_p2b, 0.95),
                    "mean_cost_diff_pct": 100.0 * (float(c_p3.mean()) - float(c_p2b.mean())) / float(c_p2b.mean()),
                })

    # Save locked outputs
    pd.DataFrame(main_rows).to_csv(CACHE_DIR / "main_policy_results.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(CACHE_DIR / "bootstrap_cis_p3_vs_p2b.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(CACHE_DIR / "ablations.csv", index=False)
    pd.DataFrame(rho_rows).to_csv(CACHE_DIR / "copula_rho_sweep.csv", index=False)
    pd.DataFrame(heat_rows).to_csv(CACHE_DIR / "sensitivity_heatmap.csv", index=False)

    meta = {
        "n_reps_main": n_reps,
        "n_reps_abl": n_reps_abl,
        "n_reps_rho": n_reps_rho,
        "n_reps_heat": n_reps_heat,
        "n_scenarios_lp": n_scen_lp,
        "horizon_weeks": H,
        "risk_lambda": lam,
        "cvar_alpha": alpha,
        "p2b_calibration": p2b_cal,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (CACHE_DIR / "experiment_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE in {meta['runtime_seconds']}s -> saved all CSV/JSON tables to {CACHE_DIR}", flush=True)
    return meta


if __name__ == "__main__":
    run_all_experiments()
