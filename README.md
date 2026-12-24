# AI-Driven Supply Chain Risk Prediction & Resilient Supplier/Inventory Optimization

A working link of our model/Project : https://ai-supply-chain-resilience-n6u3yucufpnoedg6h2frdw.streamlit.app/

An end-to-end, simulation-backed decision system linking **calibrated maritime chokepoint disruption prediction** (IMF PortWatch + lagged NY Fed GSCPI + optional GDELT BigQuery news hook) with **asset-health-driven spare-parts demand** (NASA C-MAPSS `FD001` + zero-leakage Mondrian CQR) inside a weekly rolling-horizon **two-stage `CVaR₉₅` supplier & inventory optimizer** (`SciPy HiGHS`).

> **Data Provenance:** IMF PortWatch daily chokepoint transits (`2019-01-01` → `2026-12-20`), NY Fed GSCPI (`1998-01` → `2026-11`), and NASA C-MAPSS `FD001` trajectories are **real public datasets**. Plant BOM, supplier costs/capacities, and baseline ocean-freight lead times are **semi-synthetic** and explicitly swept across sensitivity grids.

---

## Locked Headline Results

### 1. Asset-Health Demand Layer (`NASA C-MAPSS FD001`, 60/20/20 `unit_id` split)
| Benchmark | Metric | Value |
| :--- | :--- | :---: |
| **Official `test_FD001` (100 engines)** | RMSE / MAE (capped 125) | **`18.65` / `13.44`** (NASA PHM08 Score `620.1`) |
| **Official `test_FD001`** | **Mondrian CQR 80% / 90%** | **`81.0%`** (width `44.0`) / **`90.0%`** (width `54.1`) |
| **Unseen 20-unit fleet (`RUL ∈ [15, 60]`)** | `MAPIE` Global CQR 80% (baseline) | `60.9%` (width `32.0`) — plateau-diluted |
| **Unseen 20-unit fleet (`RUL ∈ [15, 60]`)** | **Mondrian CQR 80% / 90%** | **`87.9%`** (width `42.0`) / **`94.6%`** (width `52.7`) |

### 2. Maritime Risk Layer (`IMF PortWatch`, 25 major chokepoints, ≥ 16-day embargo)
| Model | Val Active (2023–25) | Val Onset Only | Test 2026 Active | Test 2026 Onset Only | Hormuz 2026 (Held-Out) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Constant base-rate Brier | `0.1423` | `0.0180` | `0.2006` | `0.0304` | `0.7628` |
| Deficit-only BSS | `+0.8205` | `+0.0802` | `+0.7855` | `-0.0053` | `+0.8861` |
| Deficit + lagged GSCPI BSS | **`+0.8033`** | **`+0.1236`** | **`+0.7844`** | `-0.0039` | **`+0.8837`** |

> **Honest News-Layer Result (Real GDELT Active!):** `50,000` real BigQuery `<PAGE_TITLE>` headlines (`2023-04` → `2026-11`, `46.9%` syndicated dupes removed → `16,379` unique lane-week articles across Suez, Panama, Bab el-Mandeb, Malacca, Hormuz). Held-out **2026** apples-to-apples ablation (5 mapped lanes, 16-day embargo, deterministic zero-memorization fact extractor):
>
> | Model | 2026 Active Brier (`BSS`) | 2026 Onset-Only Brier (`BSS`) | Hormuz 2026 Active Brier (`BSS`) |
> | :--- | :---: | :---: | :---: |
> | Constant base rate | `0.3087` (`0.000`) | `0.0356` (`0.000`) | `0.4252` (`0.000`) |
> | **`news_only`** *(zero AIS!)* | `0.2734` (**`+0.1145`**) | `0.0339` (**`+0.0483`**) | `0.3353` (**`+0.2115`**) |
> | `deficit_only` | **`0.0209` (`+0.9324`)** | **`0.0266` (`+0.2526`)** | **`0.0710` (`+0.8330`)** |
> | `deficit_plus_gscpi` | `0.0214` (`+0.9308`) | `0.0268` (`+0.2462`) | `0.0739` (`+0.8262`) |
> | `full_with_news` | `0.0211` (`+0.9317`) | `0.0267` (`+0.2487`) | `0.0719` (`+0.8310`) |

### 3. Resilient Supplier & Inventory Optimization (`R = 60` CRN reps vs. Tuned Frozen `P2b` 50/50)
| Scenario | Role | `P2b` Mean | `P3` Mean | `ΔMean` | `P2b CVaR₉₅` | **`P3 CVaR₉₅`** | **`ΔCVaR₉₅` (95% Boot CI)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Red Sea (2023–24)** | Core Backtest | `4,117` | `3,831` | **`-6.9%`** | `6,577` | **`4,331`** | **`-34.2%`** (`[-3,795, -616]`) |
| **Panama Drought (2023–24)** | Core Backtest | `3,650` | `3,682` | `+0.9%` | `4,513` | **`4,198`** | **`-7.0%`** (`[-512, +18]`) |
| **Hormuz 2026** | Held-Out Test | `5,025` | `3,967` | **`-21.1%`** | `7,979` | **`4,496`** | **`-43.7%`** (`[-3,812, -2,443]`) |
| **Ever Given 2021** | Stress-Only | `3,772` | `3,658` | **`-3.0%`** | `4,676` | **`4,135`** | **`-11.6%`** (`[-946, -193]`) |
| **Calm 2019** | Control | `3,644` | `3,592` | **`-1.5%`** | `4,706` | **`4,122`** | **`-12.4%`** (`[-946, -210]`) |

- **Ablation Drivers (`ΔCVaR₉₅` vs. full `P3`, positive = removing hurts):**
  - Removing CQR distribution (`P3-point-RUL`): **`+748` (Red Sea), `+1,171` (Hormuz)**
  - Removing Backup supplier (`P3-no-backup`): **`+488` (Red Sea), `+526` (Hormuz)**
  - Forcing static 50/50 split (`P3-fixed-split`): **`+477` (Red Sea), `+282` (Hormuz)**
  - Shuffling risk signal (`P3-shuffled-risk`): **`+305` (Hormuz, CI `[+1, +362]`), `-24` n.s. (Red Sea)**
  - Removing dynamic risk signal (`P3-no-risk`, static `p=0.12`): **`-27` n.s. (Red Sea), `-64` n.s. (Hormuz)** — honest finding showing that under low backup premiums (`+22%`), distributional CQR + `CVaR₉₅` already absorbs much of the risk.
- **2D Sensitivity Heatmap:** `P3` beats tuned `P2b` in **16/16 cells** (`+16.2%` to **`+42.9%`** `CVaR₉₅` reduction).
- **Hormuz 2026 Dark-AIS Check:** PortWatch shows collapse across **every** vessel type (`2026-01` → `2026-03`: total `58.5 → 3.2/day`, container `10.6 → 0.4/day`, cargo `27.3 → 2.3/day`, tanker `31.1 → 0.9/day`).

---

## Reproduce Everything

```bash
python -m pip install -r requirements-dev.txt
python scripts/check_and_fetch_data.py
python -m src.rul.train_cqr
python -m src.risk.train_risk_model
python -m src.eval.run_experiments
python scripts/make_figures.py
pytest -q
```

## Launch Live Demo Locally (Streamlit Community Cloud Ready)

```bash
streamlit run app/streamlit_app.py
```

Deploy directly on **Streamlit Community Cloud** pointing to `app/streamlit_app.py` (uses lightweight `requirements.txt` and precomputed `data/cache/` files; zero API keys or PyTorch/LightGBM needed at runtime).

## Generated Figures (`report/figures/`)
- `fig1_hormuz_portwatch.png` — Hormuz 2026 vessel-type collapse & model probability
- `fig2_risk_calibration.png` — Reliability diagram & BSS (`y_active` vs `y_onset`)
- `fig3_cost_cvar_pareto.png` — Risk–cost Pareto frontier across Red Sea, Panama, Hormuz
- `fig4_ablations.png` — Ablation `ΔCVaR₉₅` with paired 95% bootstrap CIs
- `fig5_copula_rho.png` — Gaussian copula `ρ` sweep & marginal invariance
- `fig6_sensitivity_heatmap.png` — 2D `ΔL × downtime/holding` heatmap
- `fig7_rul_cqr_sample.png` — Unseen C-MAPSS unit RUL & Mondrian CQR bands
