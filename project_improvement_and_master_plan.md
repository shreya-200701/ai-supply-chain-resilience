# Final Audited Master Plan (v2.0 — Zero-Loophole Spec)
## **AI-Driven Supply Chain Risk Prediction & Resilient Supplier/Inventory Optimization**

> **Status:** Fully audited against adversarial ML, OR, and systems loopholes. Supersedes the initial v1 draft (removes `DataCo`, removes `LightningRod` validation, swaps `Taiwan Eq` & `Ever Given` out of the prediction set, eliminates Newsvendor/CVaR double-counting, fixes weekly compute scaling, and adds causality unit tests).

---

## 1. Strategic Alignment With Your Submitted Title

- **Title (exact form match):** *AI-Driven Supply Chain Risk Prediction & Resilient Supplier/Inventory Optimization*
- **Hero #1 (AI Risk Prediction):** Calibrated, leakage-audited weekly probabilistic disruption risk (`P(disrupted)`) for major maritime chokepoints using GDELT news + lagged NY Fed GSCPI + trailing PortWatch transit deficit.
- **Hero #2 (Resilient Supplier & Inventory Optimization):** Weekly rolling-horizon **two-stage `CVaR₉₅` LP (`HiGHS`)** optimizing **supplier selection and dynamic order splits** across **Primary, Backup/Nearshore, and Emergency Expedite**, measured by `CVaR₉₅`, expected cost / resilience premium, downtime, and MIT **`TTS − TTR`**.
- **Differentiator (Endogenous Asset-Health Demand):** Rather than fake Poisson demand, non-stationary spare-parts demand comes from a **20–30 machine staggered-renewal fleet** driven by real **NASA C-MAPSS (`FD001`)** trajectories with calibrated **CQR** predictive distributions.

---

## 2. Final Event Design (Strictly Matched to What Each Event Tests)

| Role | Event | Why It Belongs Here | Key Caveat to Disclose |
| :--- | :--- | :--- | :--- |
| **Predictor Eval #1** | **Red Sea / Bab el-Mandeb (Late 2023–2024)** | Sustained geopolitical corridor diversion; clear signal in PortWatch. | Correlated with Suez (`chokepoint1`) — treat as **1 macro cluster**, not 2 independent events. |
| **Predictor Eval #2** | **Panama Canal Drought (2023–2024)** | Sustained climate/hydrology capacity constraint — distinct root cause. | Slow onset; tests whether news + deficit tracks prolonged recovery. |
| **Held-Out Final Test** | **Strait of Hormuz (Mar 2026+)** | Extreme shock directly inside PortWatch (`chokepoint6`). | **Two mandatory disclosures:** (1) Dark-AIS tankers inflate measured drop — inspect **`n_container` / `n_cargo` separately from `n_total`/`n_tanker`**. (2) Leakage-free *only* if pinned extraction model cutoff is **`< 2026-02-28`**. |
| **Optimizer Stress-Only** | **Suez / *Ever Given* (Mar 2021)** | Unwarned ~6-day acute accident blockage — unfair for a 1–2 week news predictor, *perfect* for testing reactive resilience. | **Never** scored inside the 1–2 week risk predictor table. |
| **Calm-Year Control** | **Normal Baseline (2019 / calm synthetic)** | Measures the **exact insurance/resilience cost premium** paid when nothing breaks. | Prevents hiding over-conservatism behind shock-only backtests. |

*(Removed: `DataCo` dropped due to parcel-vs-ocean mismatch; `Taiwan Eq 2024` dropped from core set as a fab/manufacturing shock not visible in chokepoint transits; `LightningRod` cited strictly as related work, never used for lane validation.)*

---

## 3. Exact Data Stack & Access Fallbacks

| Dataset | Exact Source & Schema | Leakage / Access Guard |
| :--- | :--- | :--- |
| **IMF PortWatch** | 28 global chokepoints, daily since **Jan 2019**. Columns: `portid` (`chokepoint1` Suez, `chokepoint6` Hormuz), `portname`, `date`, `md` (`MM-DD`), `n_container`, `n_cargo`, `n_tanker`, `n_total`, `capacity_*`. | Download full CSV once on Day 1 via PortWatch/ArcGIS REST API and cache in `data/raw/`. Track `n_container`/`n_cargo` alongside `n_total`. |
| **GDELT News Headlines** | **Primary:** BigQuery `gdelt-bq.gdeltv2.gkg_partitioned` filtered on `_PARTITIONTIME` + `V2Themes`/`V2Locations`, extracting clean headlines via **`REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>')`** (available since **Sep 2019**; HTML-unescape!). | **Day 1 check:** verify BigQuery Sandbox/free-tier auth (1 TB/mo free). **Note:** news-model window starts **Oct 2019** (Jan–Aug 2019 used only for PortWatch seasonal baseline). Fallback: curated contemporaneous RSS/archive headlines for target corridors + DOC 2.0 smoke test only (3-mo window, 250-row cap, 429s). |
| **NY Fed GSCPI** | Monthly Global Supply Chain Pressure Index (`gscpi_data.xlsx`). | **Lag strictly ≥ 1 month** (publication lag!). |
| **NASA C-MAPSS (`FD001`)** | 100 complete run-to-failure units (`train_FD001.txt`) + official right-censored test (`test_FD001.txt`, `RUL_FD001.txt`). | Split `train_FD001.txt` **by `unit_id`** (never rows): **60 train / 20 CQR calib / 20 unseen fleet simulation**. Drop 7 constant sensors; piecewise cap `RUL_max = 125`. Still report official `test_FD001` RMSE & NASA score for literature comparability. |

---

## 4. Layer-by-Layer Architecture (All 9 Loopholes Closed)

### Layer 1: AI-Driven Supply Chain Risk Prediction
- **Extraction (offline, cached once):** Pinned **pre-Feb-2026** open-weight or dated API LLM (e.g., 2025 checkpoint like `Qwen2.5-7B-Instruct` or `Llama-3.1-8B-Instruct` / verified dated API model; exact ID + release date logged). Extracts **strictly what the headline states**: `event_type`, `severity ∈ {0,1,2,3}`, and **multi-lane tags** (one headline can affect multiple chokepoints). **Never asks the LLM to forecast.** Cheap comparison: `DeBERTa-v3` zero-shot NLI.
  - *Contamination note:* Mask dates, spoiler vessel names, and retrospective phrasing before extraction; cite **`arXiv:2512.23847`** accurately as a *lookahead-bias detection test*, not proof that decoupling fixes memorization.
- **Label Definition (frozen in `docs/label_definition.md` *before* modeling):**
  - Pre-event seasonal baseline using **`md` (`MM-DD`)** from prior normal years — **excluding COVID-2020 lockdown months** (use 2019 for 2020–21).
  - **Disrupted:** weekly transits `< 80%` of baseline for **2 consecutive weeks**.
  - **Recovered:** weekly transits `> 90%` of baseline.
  - Report **sensitivity at `< 75%` and `< 85%`** (don't overfit thresholds to small `n_events`).
- **Probability Model:** Low-dimensional **L2-regularized Logistic Regression** on weekly features (`≤ 5–6` features: news velocity, mean severity, event-type flag, trailing transit deficit, GSCPI lagged ≥ 1 mo).
  - **Walk-forward split with ≥ 2-week embargo** between train and test.
  - **Effective episode count:** Report distinct macro clusters (not just row counts!).
- **Dual Evaluation Tables (no conflating onset vs persistence):**
  1. **Ex-ante onset warning** (flagging drop in `t+1..t+2` *before* onset starts).
  2. **Early regime detection / persistence** (flagging active disruption before trailing 2-wk confirmation finishes & tracking duration).
- **Mandatory Benchmarks:** (1) Constant *training-set* base rate (**Brier Skill Score**), (2) **trailing transit-deficit only** model, (3) **with vs. without news** ablation. Report calibration explicitly as indicative given rare episodes.

### Layer 2: Asset-Health Demand Layer (NASA C-MAPSS Fleet)
- **Model:** `LightGBM` quantile regressors trained on the 60 train units (rolling window features, no future leakage).
- **Conformalization:** **`MAPIE v1+` `ConformalizedQuantileRegressor`** (`.fit()` + `.conformalize(X_calib, y_calib)` on the 20 calib units; uses `confidence_level`, NOT legacy `alpha`). Check for quantile crossing.
- **Coverage verification:** Because cycles within an engine are autocorrelated, report **per-engine (unit-level) empirical coverage** inside the actionable procurement window (`true RUL ∈ [15, 60]` cycles), not just pooled rows!
- **Fleet mapping:** `N = 25` heterogeneous machines running at **`1 cycle = 1 day`**, staggered initial ages, **continuous renewal** using the **20 unseen complete trajectories**, mapped to `K = 2–3` shared critical spare-part SKUs.
- **No Double-Counting Rule:**
  - `P3` (`CVaR₉₅`) draws failure times from the **full CQR predictive distribution** (`q = 0.05..0.95`) — risk aversion enters **once**, via `CVaR₉₅`!
  - Only the separate rule-based baseline **`P1-CQR`** uses the deterministic **Newsvendor critical ratio** `q* = c_down / (c_down + c_hold)`.

### Layer 3: Bayesian-Consistent Lead-Time Bridge (Zero Magic Numbers)
Convert calibrated risk `p_t` directly into a **two-regime mixture lead-time distribution**:
$$L_p \mid p_t \;\sim\; (1 - p_t)\,F_{\text{normal}} \;+\; p_t\,F_{\text{disrupted}}$$
- `F_normal`: parametric ocean-freight Gamma/LogNormal (e.g., mean `4 weeks` / `28 days`, CV `0.15`, explicitly cited assumptions).
- `F_disrupted`: shifted by literature-grounded rerouting adder `ΔL` (e.g., Red Sea/Suez `+10–20d`, Panama `+7–14d`, Hormuz `+14–35d`), **always swept in sensitivity analysis**.
- **Shared-chokepoint correlation (`ρ`):** Sample `(D_P, D_B)` via a **Gaussian copula** keeping marginals `(p_P, p_B)` strictly fixed across `ρ_latent ∈ {0, 0.3, 0.6, 0.9}`. Report **both `ρ_latent` and realized `P(D_B=1 | D_P=1)`**, and state explicitly that **a Gaussian copula has zero tail dependence** (optional Days 15–16 check: Student-`t` copula `df=4`).

### Layer 4: Fast Weekly Two-Stage `CVaR₉₅` Optimizer (`HiGHS`)
- **Weekly decision buckets** (`Δt = 7 days`, lookahead `H = 8–10 weeks`) — matches real ocean-freight procurement *and* cuts solve time **~7×** so 200+ replications finish in minutes!
- **First-stage decisions (continuous LP + optional backup-activation fee):** `q^P_t` (Primary), `q^B_t` (Backup/Nearshore, capped `Cap^B`, premium `c^B`), `q^E_t` (Proactive Expedite, **realistic 2–5 day air-freight lag** + cap + `3–5×` cost — prevents fake zero-lag recourse!).
- **PM trigger separated cleanly from LP (keeps solver < 5 ms!):** Replace machine `i` when predictive failure risk crosses threshold `τ_PM` (or run corrective replacement + downtime if stockout occurs).
- **Objective (Rockafellar–Uryasev linear form via `scipy.optimize.milp` / `linprog` sparse HiGHS):**
  $$\min\;(1-\lambda)\,\mathbb{E}_s[\text{Cost}_s] \;+\; \lambda\,\text{CVaR}_{0.95}(\text{Cost}_s)$$
  with **`S = 80` stratified scenarios** (≥ 4 tail scenarios averaged in `CVaR₉₅`, never `S = 20`!).
- **Always report closed-loop realized simulation cost** — never the LP's internal objective value!

---

## 5. Fair Policy Matrix, Metrics & Statistical Hygiene

### Policies (Identical Plant, Identical Emergency Stockout Mechanics!)
| ID | Demand / RUL | Risk / Sourcing | Purpose |
| :--- | :--- | :--- | :--- |
| **P0** | Fixed schedule | Single-source (Primary), base stock | Traditional baseline |
| **P1** | Point RUL | Supply-blind (nominal lead time) | Standard PdM |
| **P1-CQR** | **CQR Newsvendor `q*`** | Supply-blind | Isolates **Newsvendor RUL quantile** without SC risk |
| **P2** | Fixed schedule | Risk-aware stock + news trigger | Supply-risk-only |
| **P2b** | Point RUL | **Tuned static dual-source split** (`90/10` → `50/50`) | Tuned **on pre-test calibration regime**, frozen for backtests |
| **P3-fixed** | Full CQR dist. | Fixed split + `CVaR₉₅` | Isolates **value of dynamic switching** vs `P3` |
| **P3** | **Full CQR dist.** | **News-mixture risk + dynamic 3-lever split + `CVaR₉₅`** | **Proposed System** |
| **Oracle** | Perfect RUL | Perfect realized lead times | Theoretical lower bound on cost |

*Rule:* Every policy faces the **same physical emergency-stockout recovery** (`L_E` days + downtime cost) and **same warm-up / initial inventory**. Use **Common Random Numbers (CRN)**, **`R ≥ 200` replications**, and report **paired 95% bootstrap CIs** for `ΔCost` and `ΔCVaR₉₅`.

### Core Resume / Report Headline Metrics
1. **`CVaR₉₅` cost reduction vs. tuned `P2b`** (paired with **mean cost delta / calm-year resilience premium** + 95% bootstrap CI).
2. **Brier Score & Brier Skill Score** vs. **(a) constant training-set base rate** and **(b) trailing transit-deficit-only baseline** (onsets & persistence reported separately).
3. Supporting: Unplanned downtime hours, Stockout count, Fill rate, Expedite share (`%`), **`TTS − TTR` vulnerability days**, C-MAPSS official `test_FD001` RMSE/NASA score, unit-level CQR coverage, and `ρ` copula curve.

### 5 Mandatory `pytest` Invariants (Gate Before Running Final Numbers)
1. **Inventory balance:** `I_{t+1} = I_t + arrivals_t − used_t` (zero phantom stock).
2. **Strict causality:** Perturbing any future row (`t' > t`) leaves decisions at `t` **bit-identical** (across risk, RUL, and optimizer).
3. **Bounds & caps:** `0 ≤ q^B ≤ Cap^B`, `L ≥ 1`, `p_t ∈ [0, 1]`.
4. **Oracle dominance:** `Cost(Oracle) ≤ Cost(P)` on every single CRN replication.
5. **Copula marginal invariance:** Empirical `P(D_P=1)` and `P(D_B=1)` stay equal across `ρ_latent ∈ {0, 0.3, 0.6, 0.9}` within Monte Carlo SE.

---

## 6. Clean 20-Day Schedule & Compute Plan

| Days | Focus | Gate / Deliverable |
| :--- | :--- | :--- |
| **1–2** | Scaffold repo + `pytest`; verify **PortWatch CSV, GSCPI Excel, C-MAPSS, GDELT BigQuery Sandbox (`<PAGE_TITLE>`)**; lock `docs/label_definition.md`, `configs/plant_bom.yaml`, `configs/events.yaml`. | All data verified locally, exact Hormuz `n_container`/`n_total` inspected, label spec frozen *before* any modeling. |
| **3–5** | C-MAPSS `FD001` 60/20/20 `unit_id` split; LightGBM quantile RUL + `MAPIE v1+` CQR; official `test_FD001` RMSE/NASA Score + unit-level coverage check. | `data/cache/rul_*.parquet` + causality test passing. |
| **6–8** | Weekly discrete-time fleet simulator (25 machines, renewal, `ρ` copula, `TTS/TTR`); implement `P0, P1, P1-CQR, P2, P2b` (tuned on cal regime), `Oracle`; start Report Sec 1–3. | All 5 `pytest` invariants green; baseline tables ready. |
| **9–11** | Sparse weekly `HiGHS` `CVaR₉₅` LP (`S=80`, `H=8–10 wks`, `2–5d` expedite lag); `P3-fixed` & `P3`; **deploy skeleton Streamlit Community Cloud app**. | **MVP Gate (Day 11):** Live public URL + `P3` beating baselines on scripted shocks. |
| **12–14** | Cached **pre-2026** LLM extraction (`event_type`, `severity`, multi-lane tags) + `DeBERTa-v3` check; small hand-labelled extraction F1; L2 LogReg (news + lagged GSCPI + trailing deficit) with ≥ 2-wk embargo; onset vs persistence tables. | **Cut line (Day 14):** If BigQuery hits friction, fall back to curated contemporaneous archives for the 3 corridors. |
| **15–16** | Full `R ≥ 200` CRN backtests (Red Sea, Panama, Hormuz 2026, Ever Given stress-only, 2019 calm control), bootstrap CIs, ablations (`P3-no-news`, `P3-shuffled-news`, `P3-no-CVaR`, `P3-fixed`, `P3-no-backup`), `ρ` sweep, `ΔL × cost ratio` heatmap. | Locked result CSVs + 300-DPI figures (`make_figures.py`). |
| **17–18** | Write 6–8 page report (exact title, honest disclosures: pre-2026 cutoff, AIS dark fleet, Gaussian zero tail dependence, semi-synthetic BOM); clean `README.md`. | Draft-complete PDF + reproducible repo. |
| **19** | Polish **5-tab Streamlit Community Cloud app** (zero runtime LLM/`torch`, wake test in incognito + phone); record **2-min backup video**. | Final live link + backup MP4. |
| **20** | Freeze `v1.0-submission`, wake app pre-demo, rehearse 5-min pitch + viva. | **Submitted.** |

---

## 7. Ready-to-Build Check
No further design loops needed — **every known statistical, causal, data-access, compute, and framing loophole is closed.** Say **"start Days 1–2"** to scaffold the repository, write `docs/label_definition.md`, and run live access checks on all 4 datasets.
