# Easy Guide, App Walkthrough & Presentation Script
*Written in plain, simple English so you can understand every single part yourself AND explain it confidently to your professor or judges.*

---

## Part 1 — Understand Your Whole Project in 60 Seconds

Think of a factory with **25 important machines** (like aircraft turbines or heavy compressors). Each machine needs expensive spare parts shipped by sea.

**The real-world problem:**
- Even if AI predicts *"Machine #4 will break in 30 days"*, that warning is **useless** if the ship carrying the spare part gets stuck in the **Red Sea** or **Strait of Hormuz** for 3 extra weeks.
- On the other hand, shipping-alert tools warn *"Hormuz is blocked!"*, but they **don't know** which factory machines actually need parts right now.

**What your project does (in 3 simple steps):**
1. **Predict machine failures (Demand Side):** Looks at real NASA engine sensor data (`C-MAPSS`) to predict *when* each machine will wear out—**not just one guess, but a safe range** (e.g., *"between 20 and 50 days"*).
2. **Predict shipping delays (Supply Side):** Looks at real satellite ship counts (`IMF PortWatch`), global shipping pressure (`NY Fed GSCPI`), and **50,000 real news headlines (`GDELT`)** to calculate the **chance (%)** a shipping lane will be blocked or delayed next week.
3. **Make the smartest buying decision (Optimizer):** Every week, a math solver (`HiGHS`) checks both predictions and decides **how many parts to buy from**:
   - **Primary supplier** (cheap, slower, can get stuck in chokepoints),
   - **Backup supplier** (`+22%` costlier, faster, safer route), or
   - **Emergency air freight / Expedite** (`3.5×` price, arrives in 1 week).

> **One-sentence summary to memorize:**  
> *"My project connects machine-health predictions with real-time shipping-disruption risk so a factory knows when to order spare parts, how many to order, and which supplier to use—before a blocked shipping lane shuts down the factory."*

---

## Part 2 — Simple Glossary (Every Fancy Word Made Easy)

| Term on the App / Report | What It Means in Simple English |
| :--- | :--- |
| **RUL (Remaining Useful Life)** | How many days/cycles a machine has left before it breaks. |
| **CQR (Conformalized Quantile Regression)** | Instead of guessing *"breaks in 30 days"*, it gives a **guaranteed range** like *"breaks in 15 to 55 days"*, calibrated on past mistakes. |
| **Mondrian CQR** | Our smart fix: we calibrate healthy machines separately from wearing-out machines so the range stays **accurate AND tight** right when we need to order parts. |
| **RMSE / NASA Score** | Measures how close RUL predictions are to the truth (lower = better). NASA Score punishes *late* warnings harder than *early* warnings (because missing a failure is worse!). |
| **Chokepoint** | A narrow sea bottleneck where lots of global ships must pass (Hormuz, Suez, Bab el-Mandeb, Panama, Malacca). |
| **IMF PortWatch** | Free satellite data from the IMF that counts how many ships pass through 28 sea chokepoints every single day since 2019. |
| **NY Fed GSCPI** | A monthly thermometer of global supply-chain stress (high = delays worldwide). We lag it by 1 month because it's published after the month ends. |
| **GDELT `<PAGE_TITLE>`** | A giant public database of global news headlines. We pulled **50,000 real headlines** (2023–2026) and removed **46.9% duplicate copies** (16,379 unique lane-week articles). |
| **Brier Score** | Accuracy score for probabilities (0 = perfect, 0.25 = coin flip on a 50/50 event). **Lower is better.** |
| **BSS (Brier Skill Score)** | How much better a model is than just guessing the average rate (`> 0` = beats guessing, `1.0` = perfect, `< 0` = worse than guessing). |
| **ECE** | Calibration gap: when our model says "70% chance," does it actually happen ~70% of the time? Lower is better. |
| **CVaR₉₅ (Tail Cost)** | The **average cost in the worst 5% of scenarios** (your "bad-year / disaster" cost!). Lower means better protection when crises hit. |
| **`P0`, `P1`, `P2`, `P2b`, `P3`, `Oracle`** | Different buying strategies we compare fairly in the exact same simulated factory: <br>• **`P0`**: Old-school fixed schedule, one cheap supplier.<br>• **`P1`**: Uses machine AI, ignores shipping risk.<br>• **`P1-CQR`**: Uses safe CQR range (Newsvendor rule), still ignores shipping risk.<br>• **`P2`**: Ignores machine AI, only watches shipping risk.<br>• **`P2b`**: Tough real-world rival—uses machine AI + always splits orders **50/50** between Primary and Backup.<br>• **`P3-fixed`**: Our smart optimizer, but forced to keep a 50/50 split.<br>• **`P3` (Ours!)**: Full AI + dynamic supplier switching + `CVaR₉₅` optimizer.<br>• **`Oracle`**: "Cheating" upper bound that secretly knows the exact future (no real system can beat it). |
| **`TTS − TTR` Buffer** | MIT resilience score: **Time-to-Survive** (weeks of stock you have) minus **Time-to-Recover** (weeks a disrupted order takes). **Positive = safe! Negative = danger!** |
| **Gaussian Copula `ρ`** | Controls *"how often do BOTH suppliers fail at the same time?"* (`ρ = 0` independent, `ρ = 0.9` fail together). |
| **CRN (Common Random Numbers)** | Giving every policy the **exact same luck** (same failures & delays) so our comparison is 100% fair. |
| **Ablation** | Turning off *one* part of `P3` at a time to prove which pieces actually help (and being honest if one piece helps less!). |
| **13/13 Pytest Invariants** | 13 automatic bug-checking tests that prove zero cheating, zero future-data leaks, no negative stock, and that `Oracle` always beats every real policy. |

---

## Part 3 — Explain Every Single Thing on Your App (Tab by Tab)

### Top Masthead (visible on every tab)
- **Title:** Your exact submitted project name.
- **Right side summary:**
  - `PortWatch data: through 2026-12-20` → your satellite ship data is completely up to date.
  - `50,000 GDELT headlines active` (green dot) → real news data is loaded and powering Tab 3.
  - `13 / 13 pytest invariants passed` → all automatic correctness/anti-leak checks passed.
  - `HiGHS LP · No reinforcement learning` → explains why decisions are clean math (fast & explainable), not a black-box RL agent.

---

### Tab 1: **Overview**
1. **Disruption scenario dropdown:** Switch between 5 real/control situations:
   - *Red Sea / Bab el-Mandeb (2023–24)* — prolonged conflict diversion
   - *Panama Canal Drought (2023–24)* — slow drought restriction
   - *Strait of Hormuz (2026 Held-Out)* — severe 2026 crisis held out as our hardest unseen test!
   - *Ever Given / Suez (Stress-Only)* — sudden 6-day ship blockage (tests emergency reaction, NOT news prediction)
   - *Calm Baseline (2019 Control)* — normal year (proves we don't overpay when nothing breaks!)
2. **4 KPI Numbers (top strip):** Compare **`P3` (our model)** vs **`P2b` (strong tuned 50/50 static split)**:
   - **Tail Cost (`CVaR₉₅`) vs P2b:** How much disaster-case cost we saved (`-34.2%` Red Sea, `-43.7%` Hormuz!).
   - **Mean Cost vs P2b:** Average yearly cost difference (`-21.1%` cheaper in Hormuz, `+0.9%` slightly higher in Panama).
   - **P3 Unplanned Downtime:** Average machine-weeks sitting idle waiting for a part (`0.02–0.06` vs `P0`'s `6–9`!).
   - **Avg `TTS − TTR` Buffer:** Positive means we have enough spare buffer to survive delays.
3. **World Map (left):** Real IMF PortWatch ship traffic from the latest 4 weeks vs normal baseline:
   - **Red dots (`<0.50×`)**: severe drop (*Hormuz `0.04×`*, *Bab el-Mandeb `0.44×`*)
   - **Amber (`0.50–0.85×`)**: disrupted (*Suez*, *Panama*)
   - **Green (`0.85–1.25×`)**: normal (*Malacca `1.01×`*)
   - **Blue (`>1.25×`)**: **reroute surge!** (*Cape of Good Hope `1.51×`* — +51% extra ships detouring around South Africa!)
   - **India diamond (`JNPT / Mumbai`)**: dashed lines show India's direct link to Hormuz, Red Sea, and Malacca!
4. **Service level bar chart (right):** Shows % of broken machines fixed right away without waiting (`P0 ~71–78%`, `P2b ~91–99%`, **`P3 99.7–99.9%`**).
5. **Interactive What-If Sandbox (expander at bottom):** Move 3 sliders (`λ` risk aversion, `ΔL` extra delay weeks, `ρ` shared-failure correlation) and click **Run simulation** — it actually runs the real math optimizer live right inside the browser!

---

### Tab 2: **Policies & Cost**
1. **Risk–cost frontier chart (left):** Each dot is one buying policy (`P0`…`P3`, `Oracle`).
   - Horizontal axis = average cost. Vertical axis = worst-5% disaster cost (`CVaR₉₅`).
   - **Closer to bottom-left = better!** Notice `P3` sits far below-left of `P0`, `P1`, `P2`, and `P2b` (only `Oracle`, which cheats with future knowledge, is lower).
2. **P3 supplier mix donut (right):** Shows total share of parts bought from **Primary**, **Backup**, and **Expedite** on Red Sea or Hormuz.
3. **Full policy comparison table:** Exact side-by-side numbers for all 8 policies.
4. **Dynamic order allocation timeline (bottom):** Bars show *which supplier* `P3` bought from each week; the **red line** shows predicted disruption risk `P(disrupted)`. Watch how `P3` shifts toward safer **Backup** ordering when risk climbs!

---

### Tab 3: **Chokepoints & News**
1. **PortWatch vessel chart (top):** Pick any chokepoint (e.g., *Strait of Hormuz*). Notice we plot **4 lines** separately: Total, Cargo, Tankers, and Container-only! *Why?* Because in Hormuz some tankers turn off GPS/AIS transponders ("dark ships")—showing **container ships also fell 96% (`10.6 → 0.4/day`)** proves the collapse is real!
2. **Probability calibration chart (bottom left):** Checks honesty of risk probabilities—closer to the diagonal dashed line = more trustworthy probabilities.
3. **GDELT news ablation table (bottom right):** Compares 4 models on **held-out 2026**:
   - `news_only` (zero ship data!) **beats the base-rate guess** (`BSS = +0.1145` overall, **`+0.2115` on Hormuz 2026**!).
   - `deficit_only` (`BSS = +0.9324`), `deficit_plus_gscpi` (`+0.9308`), and `full_with_news` (`+0.9317`) are all super strong—and we honestly note that adding news helps most *when ship data isn't already available*.
4. **Sample GDELT headlines table (bottom):** Lets anyone filter and inspect **real masked news headlines** (e.g., Hormuz, Red Sea, Panama, Suez, Malacca), their extracted event type, severity (`0–3`), and GDELT tone!

---

### Tab 4: **Fleet Health & Trace**
1. **4 C-MAPSS KPIs (top):** Official NASA `test_FD001` accuracy (`RMSE 18.65`) and **Mondrian CQR coverage** (**`81.0%`** vs `80%` target, **`90.0%`** vs `90%` target!). Also highlights how it beats `MAPIE` global CQR inside the urgent `[15, 60]` day window (`87.9%` vs `60.9%`).
2. **Engine curve chart (middle):** Pick any of the 20 unseen engines. Black solid line = true remaining life, dashed red = AI guess, shaded blue bands = safe 80% and 90% CQR ranges. Notice the black line stays inside the shaded band almost everywhere!
3. **Plain-English decision trace table (bottom):** Shows **week by week** what `P3` saw (`inv_end`, `backlog`, `p_risk`, `TTS − TTR`) and **exactly why** it placed each order! No black box!

---

### Tab 5: **Ablations & India**
1. **Component ablations bar chart (left):** Red bars going **right** mean *"removing this feature hurt us (increased disaster cost)!"*
   - Biggest hurt: removing CQR uncertainty (`+748` Red Sea, `+1,171` Hormuz), removing Backup supplier (`+488`/`+526`), and forcing a fixed 50/50 split (`+477`/`+282`).
   - Honest finding: `P3-no-risk` (static `p=0.12`) barely changed `CVaR₉₅` because with a `+22%` backup cost, `CQR + CVaR₉₅` already plays it smartly safe.
2. **Convergence stress test (right):** Shows what happens as both suppliers become more likely to fail together (`ρ` goes from `0` to `0.9`). `P3` still stays far cheaper than `P2b` and `P1`.
3. **2D sensitivity heatmap (middle):** Tests **16 different combinations** of delay length (`+1.5` to `+4.5` weeks) and downtime penalty (`15×` to `50×`). Every single square is **positive (`+16.2%` to `+42.9%`)**—proving `P3` wasn't just lucky with one hand-picked setting!
4. **India applicability & Limitations panels (bottom):** Explains why Hormuz, Red Sea/Suez, Malacca, and Cape of Good Hope directly matter for **India**, plus every honest assumption and limitation.

---

## Part 4 — Word-for-Word 4-Minute Live Demo Script

*(Speak slowly and smile. Click each tab right as marked!)*

**[0:00 – 0:30] Opening — Stay on Overview Tab**
> "Hello everyone. My project is *AI-Driven Supply Chain Risk Prediction & Resilient Supplier/Inventory Optimization*. The core problem is simple: predicting when a machine will break is useless if the spare part gets stuck at sea during a crisis. So I built a system that connects **machine-health AI** with **real global shipping-risk data** to decide *when* to order spares, *how many* to order, and *which supplier* to use."

**[0:30 – 1:15] Show the Map & KPIs — Overview Tab**
> "Everything here runs on real public data: **IMF PortWatch** satellite counts for 28 sea chokepoints through December 2026, the **NY Fed supply-chain pressure index**, **50,000 real GDELT news headlines**, and **NASA C-MAPSS** engine data. On this map you can literally see the **Strait of Hormuz down 96%**, **Bab el-Mandeb down 56%**, and the **Cape of Good Hope surging +51%** as ships reroute around Africa—and dotted lines show how directly Hormuz, Red Sea, and Malacca connect to India.
> I'll select **Strait of Hormuz 2026**, which we held out as our hardest unseen test. Compared to a strong calibrated 50/50 static dual-sourcing strategy (`P2b`), our proposed optimizer **`P3`** cuts worst-case disaster cost (`CVaR₉₅`) by **43.7%** and average cost by **21.1%**, with almost zero downtime."

**[1:15 – 2:00] Click Tab 2 — Policies & Cost**
> "On this Risk–Cost chart, lower-left is better. Old-school fixed ordering (`P0`) and standard supply-blind PdM (`P1`) get hit hard when ships stall. Even compared to `P2b` and `P3-fixed`, dynamic **`P3`** sits closest to the theoretical `Oracle` limit and keeps service level above **99.7%**. Below, you can see how `P3` shifts volume dynamically between Primary, Backup, and Expedite as predicted risk moves."

**[2:00 – 2:40] Click Tab 3 — Chokepoints & News**
> "Here we track container ships separately from tankers—so even though some tankers turned off GPS/AIS in Hormuz, seeing **container ships drop 96% too** proves the disruption is real. Below, we removed 46.9% duplicate headlines from 50,000 real GDELT rows and tested a **news-only** model that never sees ship counts: it still beats the base-rate guess across every 2026 test slice, including **+0.21 Brier Skill Score on Hormuz**."

**[2:40 – 3:20] Click Tab 4 — Fleet Health & Trace**
> "On the demand side, instead of guessing a single RUL number, we use **Mondrian CQR** on NASA C-MAPSS to give tight, calibrated safety ranges—hitting **81.0%** on an 80% target and **90.0%** on a 90% target on the official test set. And at the bottom is our plain-English weekly decision trace so a plant manager can audit *exactly why* every order was placed—no black-box AI."

**[3:20 – 4:00] Click Tab 5 — Ablations & India + Close**
> "Finally, we tested what actually drove our savings: **removing CQR uncertainty**, **removing the Backup supplier**, or **forcing a fixed 50/50 split** hurts tail cost the most. In this 16-cell sensitivity heatmap, **`P3`** beats tuned `P2b` in **every single cell** by **16% to 43%**. We also clearly label what is real vs. semi-synthetic, note our honest null finding on `P3-no-risk`, and pass **13 out of 13 automated pytest checks** for zero future leakage. Thank you—I'm happy to take questions!"

---

## Part 5 — Easy Viva Q&A Cheat Sheet (For Professor Questions)

1. **"Is this project really new?"**  
   *Answer:* Joint maintenance-and-spares optimization already exists, and news-alert tools already exist—we don't claim to invent either. Our contribution is connecting **real, calibrated chokepoint risk + news** with **Mondrian CQR asset-health demand** inside a transparent `CVaR₉₅` optimizer, tested on real 2023–2026 disruptions including Hormuz.
2. **"Why didn't you use Reinforcement Learning (RL)?"**  
   *Answer:* RL acts like a black box and needs huge training data. Our linear program (`HiGHS`) is fast, mathematically optimal per step, fully auditable through a weekly decision trace, and directly comparable with classical operations-research baselines.
3. **"Is all your data real?"**  
   *Answer:* Ship counts (PortWatch), pressure index (GSCPI), headlines (GDELT), and engine sensors (NASA C-MAPSS) are 100% real public data. The plant BOM, supplier prices, and baseline ocean transit days are **semi-synthetic**—so we tested them across a 16-cell sensitivity heatmap.
4. **"How do you know your model didn't cheat by peeking at the future?"**  
   *Answer:* Three safeguards: (1) strict `unit_id` splits and 16-day time embargoes, (2) GSCPI lagged by 1 full month, and (3) automated `pytest` causality tests that scramble future data and prove decisions today stay **bit-identical**.
5. **"Why did removing `P3-no-risk` barely change `CVaR₉₅`?"**  
   *Answer:* Great honest finding! When the backup supplier only costs `+22%` more and downtime is `35×` holding cost, distributional CQR + `CVaR₉₅` already hedges carefully. When backup costs are higher or real-time shocks hit before AIS drops, news risk matters more.
6. **"Why did you drop the Taiwan Earthquake and DataCo?"**  
   *Answer:* DataCo is retail parcels (0–6 days), not ocean freight. And PortWatch confirmed Taiwan Strait traffic stayed at **0.97×** normal after the April 2024 earthquake—it was a chip-factory shock, not a shipping-lane shock.
7. **"What about Hormuz 'dark ships' turning off AIS?"**  
   *Answer:* We explicitly track `n_container` and `n_cargo` separately from tankers in PortWatch. Container traffic alone fell **96%** (`10.6 → 0.4/day`), proving the drop isn't just tankers disabling AIS.
8. **"How is this relevant to India?"**  
   *Answer:* Hormuz (energy/fertilizer), Red Sea/Suez (Europe/US trade), Malacca (East Asia electronics), and Cape of Good Hope (+51% reroute surge) are India's exact core sea lifelines. Full domestic localization would just add Indian port customs dwell time, monsoon inland delays, and INR FX sensitivity.
