"""Generate 7 publication-quality 300-DPI PNG figures for the final report.

Reads strictly from data/cache/ — takes ~3 seconds to run.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CACHE_DIR = Path("data/cache")
FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def fig1_hormuz_portwatch() -> None:
    pw = pd.read_parquet(CACHE_DIR / "portwatch_weekly_panel.parquet")
    h = pw[(pw["portid"] == "chokepoint6") & (pw["week_start"] >= "2025-10-01")].sort_values("week_start")
    rp = pd.read_parquet(CACHE_DIR / "risk_predictions.parquet")
    hr = rp[(rp["portid"] == "chokepoint6")].sort_values("week_start")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True)
    ax1.plot(h["week_start"], h["n_total"], label="Total transits", lw=2.0, color="#1f4e79")
    ax1.plot(h["week_start"], h["n_cargo"], label="Cargo (incl. container)", lw=1.6, color="#2e8b57")
    ax1.plot(h["week_start"], h["n_tanker"], label="Tanker (AIS caveat)", lw=1.5, ls="--", color="#c0392b")
    ax1.plot(h["week_start"], h["n_container"], label="Container only", lw=1.4, ls=":", color="#8e44ad")
    ax1.axvline(pd.Timestamp("2026-02-28"), color="black", ls="--", lw=1.0, alpha=0.7)
    ax1.text(pd.Timestamp("2026-03-04"), ax1.get_ylim()[1] * 0.88, "28 Feb 2026", fontsize=8)
    ax1.set_ylabel("Daily vessels (weekly mean)")
    ax1.set_title("Strait of Hormuz (PortWatch Held-Out 2026): Vessel-Type Collapse & Model Risk")
    ax1.legend(ncol=2, fontsize=8)

    ax2.plot(hr["week_start"], hr["p_disrupted"], color="#d35400", lw=2.0, label="Predicted P(disrupted)")
    ax2.fill_between(hr["week_start"], 0, hr["state"], alpha=0.18, color="#c0392b", label="Disrupted state S=1")
    ax2.axvline(pd.Timestamp("2026-02-28"), color="black", ls="--", lw=1.0, alpha=0.7)
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_ylabel("Probability / State")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_hormuz_portwatch.png", bbox_inches="tight")
    plt.close(fig)


def fig2_risk_calibration() -> None:
    rm = json.loads((CACHE_DIR / "risk_metrics.json").read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8))

    for name, color, lbl in [
        ("deficit_only", "#7f8c8d", "Deficit only"),
        ("deficit_plus_gscpi", "#1f77b4", "Deficit + lagged GSCPI"),
    ]:
        pts = rm["models"][name]["reliability_val_plus_test"]
        ax1.plot([p["mean_pred"] for p in pts], [p["frac_pos"] for p in pts], "o-", color=color, label=lbl, lw=1.8)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
    ax1.set_xlabel("Mean predicted probability")
    ax1.set_ylabel("Empirical disrupted frequency")
    ax1.set_title("Reliability Diagram (Val + Held-Out 2026)")
    ax1.legend(fontsize=8)

    cats = ["Val\nActive", "Val\nOnset", "Test 2026\nActive", "Test 2026\nOnset", "Hormuz\n2026"]
    keys = ["val_2023_2025_active", "val_2023_2025_onset_only", "test_2026_active", "test_2026_onset_only", "hormuz_2026_held_out_active"]
    x = np.arange(len(cats))
    w = 0.36
    b1 = [rm["models"]["deficit_only"][k]["bss"] for k in keys]
    b2 = [rm["models"]["deficit_plus_gscpi"][k]["bss"] for k in keys]
    ax2.bar(x - w / 2, b1, w, label="Deficit only", color="#95a5a6")
    ax2.bar(x + w / 2, b2, w, label="Deficit + GSCPI", color="#1f77b4")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8)
    ax2.set_ylabel("Brier Skill Score (vs base rate)")
    ax2.set_title("BSS: Active Regime vs Ex-Ante Onset")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_risk_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig3_cost_cvar_pareto() -> None:
    df = pd.read_csv(CACHE_DIR / "main_policy_results.csv")
    scens = ["red_sea", "panama_drought", "hormuz_2026"]
    titles = ["Red Sea (2023–24)", "Panama Drought (2023–24)", "Hormuz 2026 (Held-Out)"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    colors = {
        "P0": "#7f8c8d", "P1": "#e67e22", "P1-CQR": "#f1c40f", "P2": "#16a085",
        "P2b": "#8e44ad", "P3-fixed": "#3498db", "P3": "#c0392b", "Oracle": "#2c3e50",
    }
    for ax, sid, ttl in zip(axes, scens, titles):
        sub = df[df["scenario"] == sid]
        for _, r in sub.iterrows():
            p = r["policy"]
            sz = 95 if p in ("P3", "Oracle", "P2b") else 55
            ax.scatter(r["mean_cost"], r["cvar95_cost"], s=sz, color=colors.get(p, "black"), zorder=4)
            ax.annotate(p, (r["mean_cost"], r["cvar95_cost"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
        ax.set_title(ttl)
        ax.set_xlabel("Mean Total Cost")
        if ax is axes[0]:
            ax.set_ylabel("CVaR95 Total Cost")
    fig.suptitle("Risk–Cost Frontier Across Real Disruption Events (Lower-Left = Better)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cost_cvar_pareto.png", bbox_inches="tight")
    plt.close(fig)


def fig4_ablations() -> None:
    df = pd.read_csv(CACHE_DIR / "ablations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    for ax, sid, ttl in zip(axes, ["red_sea", "hormuz_2026"], ["Red Sea (2023–24)", "Hormuz 2026 (Held-Out)"]):
        sub = df[(df["scenario"] == sid) & (df["variant"] != "P3 (Full)")].sort_values("delta_cvar95_vs_full")
        y = np.arange(len(sub))
        vals = sub["delta_cvar95_vs_full"].to_numpy()
        err_lo = vals - sub["delta_lo"].to_numpy()
        err_hi = sub["delta_hi"].to_numpy() - vals
        cols = ["#c0392b" if v > 0 else "#2e8b57" for v in vals]
        ax.barh(y, vals, xerr=[err_lo, err_hi], color=cols, alpha=0.88, capsize=3)
        ax.axvline(0, color="black", lw=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["variant"], fontsize=8.5)
        ax.set_xlabel("Δ CVaR95 Cost vs Full P3 (+ means removing hurts)")
        ax.set_title(ttl)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ablations.png", bbox_inches="tight")
    plt.close(fig)


def fig5_copula_rho() -> None:
    df = pd.read_csv(CACHE_DIR / "copula_rho_sweep.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.7))
    for p, col in [("P1", "#e67e22"), ("P2b", "#8e44ad"), ("P3", "#c0392b")]:
        sub = df[df["policy"] == p].sort_values("rho_latent")
        ax1.plot(sub["rho_latent"], sub["cvar95_cost"], "o-", color=col, lw=2.0, label=p)
    ax1.set_xlabel("Gaussian copula latent correlation ρ")
    ax1.set_ylabel("CVaR95 Total Cost")
    ax1.set_title("Chokepoint Convergence Stress Test (Red Sea)")
    ax1.legend(fontsize=8.5)

    p3 = df[df["policy"] == "P3"].sort_values("rho_latent")
    ax2.plot(p3["rho_latent"], p3["p_backup_given_primary"], "s-", color="#1f77b4", lw=2.0, label="Realized P(D_B=1 | D_P=1)")
    ax2.plot(p3["rho_latent"], p3["p_primary_realized"], "o--", color="#2e8b57", lw=1.4, label="Marginal P(D_P=1) [invariant]")
    ax2.plot(p3["rho_latent"], p3["p_backup_realized"], "^--", color="#7f8c8d", lw=1.4, label="Marginal P(D_B=1) [invariant]")
    ax2.set_xlabel("Gaussian copula latent correlation ρ")
    ax2.set_ylabel("Probability")
    ax2.set_title("Marginal Invariance & Joint Failure Risk")
    ax2.legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_copula_rho.png", bbox_inches="tight")
    plt.close(fig)


def fig6_sensitivity_heatmap() -> None:
    df = pd.read_csv(CACHE_DIR / "sensitivity_heatmap.csv")
    piv = df.pivot(index="downtime_holding_ratio", columns="reroute_adder_weeks", values="cvar95_reduction_pct")
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    vmax = max(abs(piv.to_numpy().min()), abs(piv.to_numpy().max()), 1.0)
    im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", vmin=-vmax * 0.4, vmax=vmax, aspect="auto", origin="lower")
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels([f"+{c:.1f}w" for c in piv.columns])
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels([f"{r}×" for r in piv.index])
    ax.set_xlabel("Disruption Reroute Adder (weeks)")
    ax.set_ylabel("Downtime / Holding Cost Ratio")
    ax.set_title("CVaR95 Reduction: P3 vs Tuned P2b (%)")
    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            val = piv.to_numpy()[i, j]
            ax.text(j, i, f"{val:+.1f}%", ha="center", va="center", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, label="% CVaR95 Reduction (+ favors P3)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_sensitivity_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def fig7_rul_cqr_sample() -> None:
    sim = pd.read_parquet(CACHE_DIR / "rul_sim_units.parquet")
    uid = sorted(sim["unit_id"].unique())[0]
    u = sim[sim["unit_id"] == uid].sort_values("cycle")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.fill_between(u["cycle"], u["cqr90_lo"], u["cqr90_hi"], alpha=0.18, color="#1f77b4", label="Mondrian CQR 90%")
    ax.fill_between(u["cycle"], u["cqr80_lo"], u["cqr80_hi"], alpha=0.28, color="#1f77b4", label="Mondrian CQR 80%")
    ax.plot(u["cycle"], u["true_rul_capped"], color="black", lw=2.0, label="True RUL (capped 125)")
    ax.plot(u["cycle"], u["pred_rul"], color="#d35400", lw=1.6, ls="--", label="LightGBM Point RUL")
    ax.set_xlabel("Operating cycle (= simulated day)")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_title(f"Unseen NASA C-MAPSS Unit #{uid}: Point RUL & Mondrian CQR Bands")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_rul_cqr_sample.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for fn in (
        fig1_hormuz_portwatch,
        fig2_risk_calibration,
        fig3_cost_cvar_pareto,
        fig4_ablations,
        fig5_copula_rho,
        fig6_sensitivity_heatmap,
        fig7_rul_cqr_sample,
    ):
        fn()
    print(f"Generated 7 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
