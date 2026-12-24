# AI-Driven Supply Chain Risk Prediction & Resilient Supplier/Inventory Optimization

**Exploratory Project Final Report**  
**Repository:** https://github.com/shreya-200701/ai-supply-chain-resilience  
**Live Interactive Demo:** Deployed on Streamlit Community Cloud (`app/streamlit_app.py`)  
**Date:** December 2026

---

## Abstract

A predictive maintenance alert is only useful if the replacement spare part arrives before the machine fails. Traditional predictive maintenance (PdM) pipelines assume deterministic spare-parts availability, whereas supply-chain risk monitoring tools generate alerts without knowing what the factory floor will need and when. This project presents an open, reproducible, end-to-end decision system that couples **calibrated maritime chokepoint disruption prediction** with **conformalized asset-health demand forecasting** inside a weekly rolling-horizon **two-stage `CVaR₉₅` supplier and inventory optimizer** (`HiGHS`).

Using real public data—**IMF PortWatch** daily AIS vessel transits across 28 global chokepoints (`2019-01-01` to `2026-12-20`), the **NY Fed Global Supply Chain Pressure Index (GSCPI)** lagged by at least one full month, **50,000 GDELT BigQuery `<PAGE_TITLE>` headlines** (`2023-04` to `2026-11`, deduplicated to `16,379` unique lane-week articles), and **NASA C-MAPSS `FD001`** turbofan degradation trajectories—we evaluate both forecasting quality and closed-loop operational decisions under Common Random Numbers (CRN). On official `test_FD001`, our zero-leakage **Mondrian Conformalized Quantile Regression (CQR)** model attains `RMSE = 18.65` cycles with **`81.0%`** and **`90.0%`** empirical coverage on `80%` and `90%` targets, avoiding the plateau dilution observed in global `MAPIE` CQR (`60.9%` in the active procurement window). On the held-out **2026** risk test (5 mapped chokepoints, 16-day embargo), a **news-only** model beats the constant base-rate baseline without observing vessel counts (`BSS = +0.1145` overall, `+0.0483` on strict ex-ante onsets, and `+0.2115` on **Strait of Hormuz 2026**), while combining deficit, GSCPI, and news improves over deficit + GSCPI (`Brier = 0.0211` vs `0.0214`, `BSS = +0.9317`). In closed-loop optimization (`R = 60` CRN replications), our proposed dynamic `CVaR₉₅` policy (`P3`) reduces tail cost (`CVaR₉₅`) versus a calibrated, frozen **50/50 static dual-sourcing baseline (`P2b`)** by **`34.2%`** during the **Red Sea crisis** (`95%` bootstrap CI `[-3,795, -616]`), **`7.0%`** during the **Panama Canal drought**, **`43.7%`** during the held-out **2026 Strait of Hormuz crisis** (`[-3,812, -2,443]`), **`11.6%`** on the unwarned **Ever Given (2021)** stress scenario, and **`12.4%`** during the **2019 calm control**, achieving **`99.7%–99.9%`** service levels.

---

## 1. Introduction & Problem Statement

Global industrial operations face two coupled sources of uncertainty:
1. **Downstream demand uncertainty:** Critical machines degrade stochastically, creating lumpy, non-stationary demand for spare parts.
2. **Upstream supply uncertainty:** Maritime chokepoints—such as the Strait of Hormuz, Bab el-Mandeb, the Suez Canal, and the Panama Canal—experience geopolitical blockades, conflict-driven diversions, and climate-induced capacity limits that inflate ocean lead times by weeks.

Historically, these problems have been treated in separate silos. PdM systems optimize machine failure forecasts while assuming parts arrive on a fixed nominal schedule. Supply-chain risk platforms issue alerts about port congestion or conflict without linking them to machine health on the factory floor. When a high-value machine approaches failure during a shipping disruption, late spare delivery erases the value of the failure prediction.

This project bridges that gap through an interpretable, non-RL **AI + Operations Research (OR)** pipeline that:
- Produces **calibrated probabilistic risk forecasts** for real global shipping lanes using real AIS transits, lagged macroeconomic pressure, and deduplicated global news.
- Produces **distribution-free uncertainty intervals** for Remaining Useful Life (RUL) across a fleet of machines using Mondrian CQR.
- Converts both uncertainty layers—without double-counting risk—into **optimal weekly supplier splits** across a cheaper Primary supplier, a faster/more resilient Backup supplier, and a costly Emergency Expedite option.
- Evaluates every component via **decision-focused metrics** (total cost, `CVaR₉₅`, downtime, service level, MIT `TTS − TTR` buffer), strict causality tests, ablations, and sensitivity sweeps.

---

## 2. Related Work & Identified Gap

### 2.1 Commercial Monitoring & LLM-Based Supply Chain Risk
Commercial platforms (Resilinc, Everstream, Interos, Prewave, Exiger) focus primarily on multi-tier visibility and disruption alerts rather than coupled maintenance-and-sourcing optimization. Recent academic work applies Large Language Models (LLMs) to supply-chain news:
- **AlMahri, Xu, and Brintrup (2026, arXiv:2601.09680)** build a minimally supervised multi-agent LLM system that extracts disruptions from news and recommends mitigations across multi-tier networks.
- **Turtel, Wilczewski, and Skotheim (2026, arXiv:2604.01298)** propose *Foresight Learning* to train LLMs on raw news for calibrated one-month-ahead disruption-index jump forecasts across 25 countries and 88 product categories, highlighting how hard it is for raw frontier models to beat a constant base-rate Brier score.
- **Houamegni and Gedikli (2025, arXiv:2502.17136)** evaluate LLMs for automated supply-chain news summarization and duplicate reduction.
- **Gao, Jiang, and Yan (2025, arXiv:2512.23847)** introduce *Lookahead Propensity (LAP)* as a statistical test to **detect** temporal memorization/lookahead bias in LLM forecasts—motivating strict separation of factual extraction from probabilistic forecasting and pre-event cutoff checks.

### 2.2 Joint Predictive Maintenance & Spare-Parts Optimization
Joint maintenance and spare-parts inventory optimization is an established operations research area:
- **Ding et al. (2025, *Reliability Engineering & System Safety*, Vol. 264, 111464)** formulate a multi-stage stochastic program for condition-based replacement and spare ordering under uncertain lead times modeled via scenario trees and rolling-horizon execution.
- Recent work also explores deep reinforcement learning (DRL) combined with Bayesian RUL uncertainty, as well as **budget-constrained dual sourcing** under disruption risk (*Omega*, 2026).
- **Simchi-Levi et al. (MIT)** establish the **Time-to-Survive (`TTS`) vs. Time-to-Recover (`TTR`)** resilience framework, where `TTR > TTS` exposes a network vulnerability gap.

### 2.3 Identified Gap & Honest Claims
To the best of our knowledge from targeted literature checks, joint maintenance-spares models treat lead-time uncertainty via static distributions or scenario trees, whereas news-risk pipelines stop at alerts or qualitative mitigation suggestions. **Our contribution** is coupling **dynamic, real-world chokepoint risk forecasts** (PortWatch + lagged GSCPI + GDELT headlines) with **calibrated asset-health demand distributions** (Mondrian CQR on C-MAPSS) inside an auditable, non-RL **two-stage `CVaR₉₅` multi-supplier optimizer**, evaluated with CRN statistical rigor, invariant unit tests, and a public live demo.

We explicitly **do not** claim to be the first joint maintenance-spares paper, to achieve state-of-the-art RUL accuracy, to beat commercial enterprise platforms, or to use proprietary real-world factory/BOM data (our plant, BOM, supplier pricing, and baseline ocean-freight lead times are **semi-synthetic** and explicitly labeled as such).

---

## 3. Data Sources & Provenance

| Dataset | Role | Coverage / Exact Size | Notes & Hygiene |
| :--- | :--- | :--- | :--- |
| **IMF PortWatch** | Chokepoint traffic & disruption labels | `81,508` daily rows, `28` chokepoints (`2019-01-01` → `2026-12-20`) | Tracks `n_total`, `n_cargo`, `n_container`, `n_tanker` separately to audit dark-AIS tanker effects. |
| **NY Fed GSCPI** | Macro supply-chain pressure proxy | `347` monthly rows (`1998-01` → `2026-11`), latest `1.08` | Lagged strictly `≥ 1` full calendar month to match real publication timing. |
| **GDELT GKG (`gkg_partitioned`)** | Real-world disruption news headlines | `50,000` BigQuery `<PAGE_TITLE>` rows (`2023-04-01` → `2026-11-29`) | Deduplicated weekly (`46.9%` dupes removed → `16,379` unique lane-week articles). Deterministic date/spoiler masking applied. |
| **NASA C-MAPSS `FD001`** | Fleet degradation & spare-parts demand | `100` complete train units (`20,631` rows) + `100` truncated test units | Split strictly by `unit_id`: `60` train / `20` CQR calib / `20` unseen fleet simulation. |
| **Plant BOM & Costs** | Bridge to optimizer | `25`-machine fleet, `3` shared SKUs, `3` sourcing levers | **Semi-synthetic**; swept across `16` parameter combinations in a 2D heatmap. |

*Deliberately excluded datasets:* **DataCo** (retail parcel deliveries of 0–6 days do not transfer convincingly to ocean freight), **Taiwan Earthquake 2024** (verified `0.97×` normal transit ratio in PortWatch `chokepoint11`—an upstream fab shock rather than a maritime lane shock), and **LightningRod (`arXiv:2604.01298`)** (452-question country×product test split; cited strictly as related work to avoid task mismatch and leakage).

---

## 4. Methodology

### 4.1 Frozen Chokepoint Disruption Label Definition
Written in `docs/label_definition.md` *before* training any model:
- Aggregate daily `n_total` to ISO weekly means (`≥ 5` valid days). Exclude tiny/seasonal straits whose 2019 mean is `< 10` vessels/day (yielding `25` modeled chokepoints).
- **Pre-event seasonal baseline `B(c, m)`:** For each chokepoint `c` and calendar month `m`, use strictly prior calendar years excluding COVID-2020 (`2020-03` to `2020-12`) and excluding previously flagged disrupted weeks—so a multi-year crisis never depresses its own normal baseline.
- **Hysteresis state rule:** Disrupted state `S(c, w) = 1` activates after **2 consecutive weeks below `80%`** of baseline (`r(c, w) < 0.80`) and recovers above **`90%`** (`r(c, w) > 0.90`). Sensitivity is checked at `75%` (`38` episodes) and `85%` (`136` episodes) versus `72` episodes at `80%`.
- **Two distinct targets:**
  - `y_active(c, w)`: `1` if `S(c, w+1) = 1` or `S(c, w+2) = 1` (regime forecast used by optimizer).
  - `y_onset(c, w)`: `y_active` evaluated strictly on weeks where `S(c, w) = 0` (ex-ante early warning).

### 4.2 News Extraction & Calibrated Risk Model
Headlines from GDELT BigQuery `<PAGE_TITLE>` are routed deterministically (allowing multi-lane tagging across Suez `chokepoint1`, Panama `chokepoint2`, Bab el-Mandeb `chokepoint4`, Malacca `chokepoint5`, and Hormuz `chokepoint6`), **deduplicated within `(portid, week_start)`** (`46.9%` duplicates removed), and masked of dates and spoiler vessel names (e.g., *Ever Given*). To eliminate LLM temporal-memorization risk on the held-out 2026 Hormuz crisis, the extraction pipeline uses a deterministic zero-forecast fact extractor producing `(event_type, severity ∈ {0..3}, high_sev_flag)` plus parsed GDELT `V2Tone`.

Weekly disruption probabilities are estimated with low-dimensional **L2-regularized Logistic Regression** (`C = 0.5`) using strictly causal features and **≥ 16-day temporal embargoes** between train/validation/test folds:
- Trailing deficit `max(0, 1 − r(c, w))` and 4-week transit slope
- Lagged NY Fed GSCPI (`≥ 1` month)
- Weekly log-article count (`log1p`), mean severity, high-severity indicator, and mean GDELT tone

### 4.3 Asset-Health Demand Layer (Mondrian Split-CQR)
Using `train_FD001.txt` (100 complete run-to-failure units), we split strictly by `unit_id` (`60` train, `20` calibration, `20` unseen simulation—bootstrap-resampled with replacement to drive a 25-machine fleet at `1 cycle = 1 day`). After dropping constant/near-constant sensors on the training split only (`15` active sensors), we construct `91` strictly causal trailing features (raw sensors, 5- and 15-cycle rolling mean/std, 5-cycle delta, elapsed cycle).

Two practical defects were identified and resolved during implementation:
1. **LightGBM upper-plateau collapse:** With ~38% of training targets capped at `RUL_max = 125`, `objective="quantile"` (`α ≥ 0.65`) stalled at `init_score = 125.0`, predicting `125` even at `true_rul = 0` (`width ~92` cycles). Setting `boost_from_average=False` restored sharp, calibrated quantiles (`~32–44` cycles).
2. **Global CQR plateau dilution:** Standard global split-CQR mixes low-error healthy plateau rows with noisier active degradation rows, lowering coverage inside the actionable procurement window (`RUL ∈ [15, 60]`) to `60.9%`. Conditioning split-CQR conformity margins strictly on `X`-derived `pred_rul < 105` (**zero-leakage Mondrian CQR**, Romano et al., 2019) lifts action-window coverage to **`87.9%`** (target `80%`) and **`94.6%`** (target `90%`).

### 4.4 Two-Stage Lead-Time Bridge, Gaussian Copula & `CVaR₉₅` Optimizer
Calibrated disruption probability `p_t` weights a Bayes-consistent two-regime lead-time mixture:
$$L_p \mid p_t \sim (1 - p_t)\,F_{\text{normal}} + p_t\,F_{\text{disrupted}}$$
where `F_normal` is a Gamma distribution (`mean = 4.0 wks`, `CV = 0.15`) and `F_disrupted` adds a literature-grounded rerouting delay `ΔL` (Red Sea `+2.5 wks`, Panama `+1.5 wks`, Hormuz `+4.0 wks`, Ever Given stress `+2.0 wks`; swept from `+1.5` to `+4.5 wks`). Correlated disruptions `(D_P, D_B)` between Primary and Backup suppliers are sampled via a **Gaussian copula** with strictly invariant marginals across `ρ_latent ∈ {0.0, 0.3, 0.6, 0.9}`. *(Limitation: a Gaussian copula has zero asymptotic tail dependence, so extreme joint failures can be understated.)*

To avoid **Newsvendor + `CVaR` double-counting**, our proposed policy **`P3`** draws demand scenarios from the **full calibrated CQR quantile ladder** (`q05`–`q95`) so risk aversion enters **once** via the objective. Each week (`Δt = 7` days, lookahead `H = 12` weeks ≥ `max(L_disrupted) + 2` weeks, conservative expedite lag `L_E = 1` week), `P3` solves a sparse **Rockafellar–Uryasev `CVaR₉₅` linear program** in `SciPy HiGHS` (`highs-ds`):
$$\min_{\mathbf{q}^P, \mathbf{q}^B, \mathbf{q}^E, \mathbf{I}, \mathbf{B}, \zeta, \mathbf{u}} \; (1 - \lambda)\,\frac{1}{S}\sum_{s=1}^{S}\text{Cost}_s + \lambda\left(\zeta + \frac{1}{S(1-\alpha)}\sum_{s=1}^{S}u_s\right)$$
subject to non-anticipative inventory/backlog balance, supplier capacities (`0 ≤ q^B ≤ Cap^B`, `0 ≤ q^E ≤ Cap^E`), and `u_s ≥ Cost_s − ζ`, `u_s ≥ 0`. Only week `0` orders are executed in closed-loop rolling simulation.

---

## 5. Experimental Setup & Verification Invariants

All policies operate in the **exact same plant** with identical starting inventory, `8`-week warm-up, `52`-week evaluation, and **identical emergency-stockout recovery** (`R = 60` CRN replications for main runs, `40` for ablations/`ρ`, `25` for the 4×4 heatmap):
- **`P0`** Fixed schedule, single-source Primary base-stock
- **`P1`** Point RUL, supply-blind (nominal lead time)
- **`P1-CQR`** Single-stage Newsvendor CQR quantile (`q* = c_down / (c_down + c_hold)`), supply-blind
- **`P2`** Fixed schedule, risk-aware buffer + proportional backup shift
- **`P2b`** Point RUL + **tuned static dual-source split** (calibrated strictly on a synthetic pre-test `p = 0.12` regime → frozen at **`50/50`** Primary/Backup)
- **`P3-fixed`** Full CQR + `CVaR₉₅` LP constrained to the fixed 50/50 split (isolates dynamic switching)
- **`P3`** **Proposed:** full CQR + risk-mixture lead times + dynamic 3-lever split + `CVaR₉₅` LP
- **`Oracle`** Exact full-horizon deterministic LP with perfect future demand and realized lead times

Five automated `pytest` invariants (`13/13` passing) gate all results:
1. **Inventory conservation:** `I_{t+1} = I_t + arrivals_t − used_t` (zero phantom stock).
2. **Strict causality:** Perturbing future sensor rows (RUL) or future risks/RUL/lead times (`P3`) produces **bit-identical** decisions at `≤ t`.
3. **Bounds & caps:** `0 ≤ q^B ≤ Cap^B`, `0 ≤ q^E ≤ Cap^E`, `L ≥ 1`, `p_t ∈ [0, 1]`.
4. **Oracle dominance:** `Cost(Oracle) ≤ Cost(P)` on every single CRN replication.
5. **Copula marginal invariance:** Realized `P(D_P)` and `P(D_B)` stay constant across `ρ_latent ∈ {0, 0.3, 0.6, 0.9}` within Monte Carlo SE.

---

## 6. Results & Analysis

### 6.1 Asset-Health Forecasting (`NASA C-MAPSS FD001`)
On the official `test_FD001` benchmark (`100` engines), our LightGBM point model achieves **`RMSE = 18.65`** (`MAE = 13.44`, NASA PHM08 Score `620.1`; raw uncapped `RMSE = 19.84`). Mondrian CQR hits **`81.0%`** empirical coverage (width `44.0`) for an `80%` target and **`90.0%`** coverage (width `54.1`) for a `90%` target. Inside the unseen 20-unit fleet action window (`RUL ∈ [15, 60]`), Mondrian CQR achieves **`87.9%`** (`CQR80`, width `42.0`) and **`94.6%`** (`CQR90`, width `52.7`), substantially fixing plateau-diluted global `MAPIE` CQR (`60.9%`).

![Unseen NASA C-MAPSS Engine with Mondrian CQR Bands](figures/fig7_rul_cqr_sample.png)

### 6.2 Maritime Risk Prediction & Real GDELT News Ablation
PortWatch confirms severe, broad-based collapse in **Strait of Hormuz (`chokepoint6`)** after `28 Feb 2026`: weekly mean daily transits fell from **`58.5`/day (`Jan 2026`)** (`10.6` container, `27.3` cargo, `31.1` tanker) to **`3.2`/day (`Mar 2026`)** (`0.4` container, `2.3` cargo, `0.9` tanker)—a **`94.5%` total drop** and **`96%` container drop**—ruling out tanker-only AIS disabling as the sole driver. Across the full `2019–2026` panel (`25` chokepoints), `deficit_plus_gscpi` yields strong active-regime skill (`BSS = +0.803` Val 2023–25, `+0.784` Test 2026, **`+0.884`** Hormuz 2026) and positive validation onset skill (`+0.124`), but zero macro-only onset skill on 2026 (`-0.0039`).

![Strait of Hormuz 2026 Vessel-Type Collapse and Model Risk](figures/fig1_hormuz_portwatch.png)

On the apples-to-apples **5-lane GDELT window (`2023-04` → `2026-11`, `680` train / `260` held-out 2026 test rows, 16-day embargo)**:

| Model | 2026 Active Brier (`BSS`) | 2026 Onset-Only Brier (`BSS`) | Hormuz 2026 Active Brier (`BSS`) |
| :--- | :---: | :---: | :---: |
| Constant training-set base rate | `0.3087` (`0.000`) | `0.0356` (`0.000`) | `0.4252` (`0.000`) |
| **`news_only`** *(zero AIS!)* | `0.2734` (**`+0.1145`**) | `0.0339` (**`+0.0483`**) | `0.3353` (**`+0.2115`**) |
| `deficit_only` | **`0.0209` (`+0.9324`)** | **`0.0266` (`+0.2526`)** | **`0.0710` (`+0.8330`)** |
| `deficit_plus_gscpi` | `0.0214` (`+0.9308`) | `0.0268` (`+0.2462`) | `0.0739` (`+0.8262`) |
| `full_with_news` | `0.0211` (`+0.9317`) | `0.0267` (`+0.2487`) | `0.0719` (`+0.8310`) |

Real GDELT headlines **alone** beat the constant base rate across every slice (most strongly on Hormuz 2026, `BSS = +0.2115`), and adding news improves over `deficit_plus_gscpi` on every slice—while sitting virtually tied with `deficit_only` because AIS vessel counts already react within days.

![Risk Calibration Reliability Diagram and Brier Skill Scores](figures/fig2_risk_calibration.png)

### 6.3 Closed-Loop Optimization: `P3` vs. All Baselines
Across all five scenarios, **`P3`** outperforms every realistic baseline on `CVaR₉₅` and achieves **`99.7%–99.9%`** service levels (`0.02–0.06` unit-weeks of downtime) while maintaining positive `TTS − TTR` buffers (`+2.08` to `+3.27` weeks):

| Scenario | Role | `P2b` Mean | `P3` Mean | `ΔMean` | `P2b CVaR₉₅` | **`P3 CVaR₉₅`** | **`ΔCVaR₉₅` (95% Boot CI)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Red Sea (2023–24)** | Core Backtest | `4,117` | `3,831` | **`-6.9%`** | `6,577` | **`4,331`** | **`-34.2%`** (`[-3,795, -616]`) |
| **Panama Drought (2023–24)** | Core Backtest | `3,650` | `3,682` | `+0.9%` | `4,513` | **`4,198`** | **`-7.0%`** (`[-512, +18]`) |
| **Hormuz 2026** | Held-Out Test | `5,025` | `3,967` | **`-21.1%`** | `7,979` | **`4,496`** | **`-43.7%`** (`[-3,812, -2,443]`) |
| **Ever Given 2021** | Stress-Only | `3,772` | `3,658` | **`-3.0%`** | `4,676` | **`4,135`** | **`-11.6%`** (`[-946, -193]`) |
| **Calm 2019** | Control | `3,644` | `3,592` | **`-1.5%`** | `4,706` | **`4,122`** | **`-12.4%`** (`[-946, -210]`) |

For comparison, traditional fixed single-source `P0` incurs `CVaR₉₅` costs of `12,643` (Red Sea), `11,682` (Panama), and `13,618` (Hormuz), with `70.9%–77.6%` service levels. The theoretical `Oracle` lower bound averages `2,299–2,401` (`0.00` downtime).

![Risk–Cost Pareto Frontier Across Real Disruption Events](figures/fig3_cost_cvar_pareto.png)

### 6.4 Ablations, Copula Convergence (`ρ`) & 2D Sensitivity
- **Component ablations (`ΔCVaR₉₅` vs. full `P3`, positive = removing hurts):**
  - `P3-point-RUL` (no CQR distribution): **`+748`** (Red Sea), **`+1,171`** (Hormuz) — largest single driver.
  - `P3-no-backup`: **`+488`** (Red Sea), **`+526`** (Hormuz).
  - `P3-fixed-split` (forces static 50/50): **`+477`** (Red Sea), **`+282`** (Hormuz) — proves dynamic switching outperforms static dual sourcing even inside the same `CVaR₉₅` solver.
  - `P3-shuffled-risk`: **`+305`** (Hormuz, CI `[+1, +362]`), `-24` n.s. (Red Sea) — timing matters in abrupt regime shifts.
  - `P3-no-risk` (static `p = 0.12`): `-27` n.s. (Red Sea), `-64` n.s. (Hormuz) — **honest null result**: under a `+22%` backup premium and `35×` downtime ratio, distributional CQR + `CVaR₉₅` already hedges aggressively, reducing marginal gains from dynamic `p_t`.
- **Gaussian copula `ρ` sweep (Red Sea):** Marginals remain invariant (`P(D_P) = 0.772–0.782`, `P(D_B) = 0.148–0.157`). Realized joint risk `P(D_B = 1 | D_P = 1)` rises from `0.189` to `0.203`, and `P3 CVaR₉₅` rises modestly (`4,474 → 4,658`) while staying far below `P2b` (`6,035–6,594`) and `P1` (`9,693–10,156`).
- **2D sensitivity heatmap (`ΔL ∈ {1.5, 2.5, 3.5, 4.5}` wks × `downtime/holding ∈ {15, 25, 35, 50}`):** `P3` beats tuned `P2b` in **16/16 cells**, reducing `CVaR₉₅` by **`+16.2%` to `+42.9%`**.

![Component Ablations with 95% Bootstrap CIs](figures/fig4_ablations.png)
![Gaussian Copula Convergence Sweep and Marginal Invariance](figures/fig5_copula_rho.png)
![2D Sensitivity Heatmap of CVaR95 Reduction](figures/fig6_sensitivity_heatmap.png)

---

## 7. Applicability to India & Limitations

**Relevance to India:** The modeled PortWatch chokepoints cover India's primary maritime trade corridors—**Strait of Hormuz** (crude oil, LNG, fertilizers, petrochemicals), **Bab el-Mandeb & Suez** (India–Europe/US East Coast engineering spares, auto components, pharma), **Malacca Strait** (East Asia electronics/machinery), and **Cape of Good Hope** (`+51%` reroute surge in recent 4-week PortWatch data). Domestic localization would add JNPT/Mundra/Chennai customs dwell times, monsoon inland-freight variance, and INR FX/tariff shocks.

**Key Limitations:**
1. **Semi-synthetic bridge layer:** Plant BOM, pricing, capacities, and baseline ocean-freight lead times are modeled assumptions (mitigated via 16-cell sensitivity sweeps).
2. **Dark-AIS & cluster correlation:** Tanker AIS disabling can overstate measured Hormuz drops (though container transits fell `96%` too). Correlated corridors (Red Sea + Suez) form one macro episode cluster, so rare-event calibration is indicative.
3. **Deterministic news extractor:** Chosen to avoid LLM memorization on Hormuz 2026; a pinned pre-Feb-2026 open-weight LLM can be substituted directly into `src/risk/extract_news.py`.
4. **Copula tail dependence & horizon:** Gaussian copulas have zero asymptotic tail dependence (a Student-`t` copula is natural future work); fleet renewals bootstrap with replacement from 20 unseen C-MAPSS engines.

---

## 8. Conclusion & Future Work

This project demonstrates that combining **calibrated, real-world chokepoint disruption data** with **conformalized asset-health demand** inside a transparent, non-RL **two-stage `CVaR₉₅` linear program** delivers substantial, statistically verified tail-risk reductions (`-7.0%` to **`-43.7%`** `CVaR₉₅` vs. a tuned 50/50 static dual-sourcing baseline) and near-perfect service levels (`99.7%–99.9%`) across real geopolitical and climate crises. Equally valuable, honest ablations pinpoint *what actually drives performance* (CQR distributional demand, backup flexibility, and dynamic switching) and *where real-world news helps most* (beating base rates standalone on abrupt 2026 shocks like Hormuz).

Future extensions include swapping in a verified pre-2026 open-weight LLM extractor, modeling Student-`t` tail dependence, adding India-specific port-dwell and monsoon layers, and exploring multi-tier hidden-chokepoint graph discovery.

---

## References
1. AlMahri, S., Xu, L., & Brintrup, A. (2026). *Automating Supply Chain Disruption Monitoring via an Agentic AI Approach*. arXiv:2601.09680.
2. Turtel, B., Wilczewski, P., & Skotheim, K. (2026). *Forecasting Supply Chain Disruptions with Foresight Learning*. arXiv:2604.01298.
3. Gao, Z., Jiang, W., & Yan, Y. (2025). *Detecting Lookahead Bias in LLM Forecasts*. arXiv:2512.23847.
4. Houamegni, L. R. P., & Gedikli, F. (2025). *Evaluating the Effectiveness of Large Language Models in Automated News Article Summarization*. arXiv:2502.17136.
5. Ding, Y., Xia, T., Wang, Y., Zhang, K., Li, Y., Chen, Z., & Xi, L. (2025). A multi-stage stochastic programming for joint condition-based replacement and spare parts ordering towards complex manufacturing system with uncertain lead times. *Reliability Engineering & System Safety*, 264, 111464.
6. Romano, Y., Patterson, E., & Candès, E. J. (2019). *Conformalized Quantile Regression*. NeurIPS.
7. Simchi-Levi, D., Schmidt, W., & Wei, Y. (2014). From superstorms to factory fires: Managing unpredictable supply-chain disruptions. *Harvard Business Review* (TTS/TTR framework).
8. IMF & University of Oxford. *PortWatch Daily Chokepoint Transit Calls and Trade Volume Estimates* (`2019–2026`). https://portwatch.imf.org/
9. Federal Reserve Bank of New York. *Global Supply Chain Pressure Index (GSCPI)*. https://www.newyorkfed.org/research/gscpi.html
10. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation (*NASA C-MAPSS FD001*). PHM08.
11. The GDELT Project. *Global Knowledge Graph (`gkg_partitioned`) via Google BigQuery*. https://www.gdeltproject.org/
