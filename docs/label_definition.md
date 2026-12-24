# Frozen Label Definition & Evaluation Protocol
*(Written BEFORE training any predictive model — do not alter thresholds post-hoc to chase test metrics.)*

## 1. Purpose
Define an objective, leakage-free, reproducible binary disruption target for global maritime chokepoints using **IMF PortWatch** daily AIS transit data, together with strict temporal splits, baseline exclusions, and benchmark definitions.

---

## 2. Primary Target Variable (Weekly Aggregation)

For each chokepoint `c` and ISO calendar week `w` (Monday–Sunday):

1. **Primary traffic metric:** `T_total(c, w)` = 7-day mean of `n_total` (daily unique vessel transits).
2. **Cargo-specific diagnostic metric (mandatory for Hormuz 2026):** `T_cargo(c, w)` = 7-day mean of `n_cargo` (and `n_container` separately), reported alongside `T_total` to expose dark-AIS skew in tanker counts (`n_tanker`).
3. **Minimum data completeness:** A week is valid if it contains `≥ 5` non-missing daily records.

### Pre-Event Seasonal Baseline `B(c, m)`
To prevent **lookahead leakage** AND prevent **COVID-2020** from depressing normal baselines:
- For every chokepoint `c` and calendar month `m ∈ {1..12}`, compute `B(c, m)` strictly from **prior calendar years** before the evaluation window, **excluding COVID-2020** (`2020-03-01` through `2020-12-31`):
  - For evaluating `2020`–`2021`: use `2019` month `m` mean/median (`2019-01`–`2019-12`).
  - For evaluating `2022`–`2026`: use the median of valid prior non-COVID calendar years strictly `< eval_year` (e.g., for `2023`, years `{2019, 2021, 2022}`; for `2026`, years `{2019, 2021, 2022, 2023, 2024, 2025}` excluding any weeks already flagged as disrupted for that chokepoint so a multi-year crisis like Red Sea does *not* redefine its own baseline downward!).
- Define the **weekly transit ratio**:
  $$r(c, w) = \frac{T_{\text{total}}(c, w)}{B(c, m(w))}$$

### Hysteresis State Rule (Frozen A Priori)
To avoid noisy single-week fluctuations and avoid losing signal during prolonged crises:
- **Disrupted state `S(c, w) = 1`** triggers on week `w` once `r(c, w) < 0.80` **AND** `r(c, w-1) < 0.80` (**2 consecutive weeks below 80%** of pre-event seasonal baseline).
- **Recovery (`S(c, w)` returns to `0`)** occurs once `r(c, w) > 0.90` (above **90%** of baseline).
- *(Sensitivity check only — never used to pick winners):* Repeat label construction at **onset `< 0.75`** and **`< 0.85`** (keeping recovery at `+0.10` above onset).

---

## 3. Prediction Targets & Two Separate Evaluation Tables

Using **only information available at or before the end of week `w`** (`pub_date ≤ week_end(w)`, GSCPI lagged `≥ 1 month`):

| Target | Formula | What It Tests |
| :--- | :--- | :--- |
| **`y_active(c, w)`** *(primary regime forecast)* | `1` if `S(c, w+1) = 1` **or** `S(c, w+2) = 1` | Will the chokepoint be disrupted in the next 1–2 weeks? Used directly inside `L_p \| p_t`. |
| **`y_onset(c, w)`** *(strict ex-ante onset warning)* | `y_active(c, w)` evaluated **strictly on rows where `S(c, w) = 0`** | Can news warn *before* the 2-week sustained drop completes? Scored **separately** from ongoing persistence! |

---

## 4. Temporal Splits, Embargo & Feature Rules

- **News-model window start:** **October 2019** (because GDELT BigQuery `<PAGE_TITLE>` begins Sep 2019; Jan–Sep 2019 serves strictly as PortWatch baseline history).
- **Embargo:** At least **2 full weeks** gap between any training fold end and validation/test fold start (prevents target-window overlap leakage across `w+1..w+2`).
- **Held-out final test:** **Strait of Hormuz (`chokepoint6`), Dec 2025 – Dec 2026** (never touched during feature selection, regularization tuning, or `P2b` split tuning).
- **Macro lag:** NY Fed **GSCPI** lagged by **at least 1 full calendar month** (reflects actual publication date).
- **Cluster reporting:** Report **both** raw weekly rows `(c, w)` **and** distinct **macro episode cluster count** (e.g., Red Sea + Suez 2023–24 = **1** cluster, not 2 independent events!).
- **Low-dimensional model:** L2-regularized Logistic Regression, `≤ 6` features:
  1. Trailing weekly transit deficit: `max(0, 1 - r(c, w))`
  2. Trailing 4-week transit slope
  3. Lagged GSCPI (≥ 1 mo)
  4. Weekly relevant headline count (log1p)
  5. Mean LLM-extracted headline severity (`0–3`)
  6. Binary high-severity disruption-type indicator (conflict / blockade / drought / port closure)

---

## 5. Mandatory Risk-Predictor Benchmarks

1. **Constant training-set base rate** (`p_hat = mean(y_train)`) — report **Brier Score** and **Brier Skill Score (`BSS = 1 - Brier / Brier_base`)**.
2. **Trailing transit-deficit-only model** (Logistic Regression using features 1–3, *zero news*).
3. **Full model with news features** (features 1–6) — isolates incremental value of news on both **`y_active`** and **`y_onset`** separately!
4. **LLM extraction discipline:** Pinned **pre-2026-02-28** model snapshot; extracts *only* stated facts `(event_type, severity, multi-lane tags)`, never forecasts; date/spoiler masking applied; `DeBERTa-v3` run offline as cheap comparison.
   - Cite **`arXiv:2512.23847`** accurately as a *test for detecting lookahead bias*, NOT proof that decoupling extraction removes memorization.
   - Because rare chokepoint episodes yield small effective `N`, treat calibration metrics (`ECE`, reliability diagrams) as **indicative**.
