# Explo Project Brief: Lead-Time-Aware Predictive Maintenance and Risk-Aware Sourcing

*Last updated: 19 Dec 2026. Status: idea finalised, literature check done, build not started.*

---

## 1. One-line summary

A simulation-backed decision system that links **machine health predictions (RUL)** with **news-derived, time-varying supplier risk** to decide *when to maintain, when to order spares, and which supplier to use*, evaluated on **total cost and downtime** against realistic baselines.

## 2. Where this came from

- Submitted explo topic: *AI-Driven Supply Chain Risk Prediction & Resilient Supplier/Inventory Optimization.*
- Goals: resume-worthy for internships, impressive to professors/judges, solves a real problem, better than or different from what exists.
- Constraints: no RL (prefer NLP/CV-style ML), about 20 days to complete.
- Decision: merge **Idea A** (news-to-sourcing supply risk pipeline) with **Idea B** (maintenance-aware spare-parts and supplier resilience).

## 3. The problem

A predicted machine failure is only useful if the replacement part arrives in time.

- Predictive maintenance usually assumes spares are available on schedule.
- Supply-risk tools raise alerts but do not know what the factory floor will need and when.
- Result: a good prediction is erased by a late part.

## 4. Literature check: what already exists

### Commercial platforms (monitoring and alerts)
Resilinc, Everstream, Interos, Exiger, Prewave and similar tools do multi-tier mapping and risk alerts. Industry commentary says the next step is moving from alerts to action. They are closed and enterprise-focused.

### Joint predictive maintenance and spare parts (established area, do NOT claim it as new)
- Joint maintenance and spare-parts optimisation is a long-standing research area (reviewed in IMA J. Management Mathematics, 2024).
- Ding, Xia, Wang, Zhang (2025), *Reliability Engineering & System Safety*: multi-stage stochastic programming for condition-based replacement and spare ordering with **uncertain lead times**, modelled by a scenario tree.
- A 2026 *Scientific Reports* paper: Bayesian RUL uncertainty (Monte Carlo Dropout) with a deep-RL agent for joint inventory-maintenance decisions.
- Dendauw et al. and older work: PHM-based joint maintenance-inventory policies beat periodic ones.
- Multi-location spare parts with several suppliers and lead times (arXiv 1810.06315).

### News and LLMs for supply-chain risk (also established)
- AlMahri, Xu, Brintrup (2026, arXiv 2601.09680): seven-agent LLM system that extracts disruptions from news, maps them to multi-tier supplier networks, and recommends mitigations. Evaluated on 30 synthesised scenarios.
- arXiv 2604.01298: forecasting disruption-index jumps one month ahead from news (open evaluation dataset).
- News summarisation for supply-chain risk with LLMs (arXiv 2502.17136).
- Gabellini et al. (2025): risk-informed supplier selection and order allocation with predicted delivery delays.
- A recent proposal states that no framework continuously converts real-world events into a risk index feeding supplier selection and order allocation; it is a proposal, not a finished tested system.

### Identified gap (basis of this project)
The two literatures sit side by side. Joint maintenance-spares work models lead-time uncertainty as **static distributions or scenario trees**. News-risk work stops at **supplier alerts and mitigation suggestions**. In my searches I did **not** find work that feeds **dynamic, news-derived supplier risk** into a **maintenance-and-spares decision** and evaluates the result by **cost and downtime** with calibrated uncertainty on both sides.

> Caveat: this is based on a targeted but non-exhaustive search. Phrase it as "to the best of our knowledge" and re-check Google Scholar and arXiv just before submission.

## 5. What to claim (and what not to)

### Safe claims
1. A framework that couples news-derived, time-varying supplier risk with RUL-driven maintenance and spares decisions.
2. **Calibrated uncertainty on both sides**: conformal prediction intervals for RUL, and calibrated disruption regimes for lead times.
3. **Decision-focused evaluation**: total cost, downtime, stockouts, CVaR, not just prediction accuracy.
4. **Value-of-information ablations**: how much each component (RUL calibration, news signal, backup sourcing) reduces cost.
5. An open, reproducible simulation benchmark.

### Do NOT claim
- "First ever" joint maintenance and spares optimisation (it is not).
- Real deployment, real multi-tier supplier data, or beating commercial platforms.
- State-of-the-art RUL accuracy (RUL is a component, not the contribution).
- That the bridge layer (BOM, suppliers, costs) is real data. It is semi-synthetic and must be labelled as such.

## 6. System architecture

1. **Failure layer.** Predict RUL on NASA C-MAPSS (FD001, optionally FD003) with a simple model (gradient boosting or small GRU/1D-CNN) plus split-conformal intervals. Report RMSE, NASA score and interval coverage.
2. **Signal layer (NLP).** Collect headlines/articles for real disruption events. Use an LLM or zero-shot classifier to extract event type, region, severity and affected route/industry. Evaluate extraction on a small hand-labelled set (about 60 items).
3. **Supplier risk layer.** Map severity to a regime-switching lead-time model per supplier (normal vs disrupted: lead-time inflation factor and disruption probability). Calibrate against documented delays and a public disruption proxy (for example the NY Fed Global Supply Chain Pressure Index; verify availability).
4. **Decision layer.** Joint policy for maintenance timing, order timing/quantity, and supplier choice (primary vs costlier backup, dual-sourcing trigger). Solve with a scenario-based or CVaR model, or a simulation-tuned policy. No RL.
5. **Simulator and evaluation.** A plant of N machines (C-MAPSS units as machines), a small bill of materials mapping components to spare-part types, 2 suppliers per part. Rolling-horizon replanning.

### Policies to compare
| ID | Maintenance | Sourcing | Purpose |
|---|---|---|---|
| P0 | Fixed schedule | Cost-only, base stock | Industry-style baseline |
| P1 | RUL-based | Supply-blind (assumes mean lead time) | Standard PdM |
| P2 | Fixed schedule | Risk-aware stock | Supply-risk-only |
| P3 | RUL-based, conformal | News-informed risk, backup sourcing, CVaR | **Proposed** |
| Oracle | Perfect RUL and perfect lead times | | Upper bound on gain |

### Metrics
Total cost, downtime hours, stockout count, service level, CVaR95 of cost, cost premium paid for resilience.

### Ablations
P3 without news signal; without conformal intervals (point RUL); without backup supplier; with random instead of news-derived risk.

### Backtest events (real, named)
Suez blockage (2021), Red Sea diversions (2023-24), Taiwan earthquake (2024); COVID-19 as an optional extra. Use 3 to 4 events and no more.

## 7. Scope decisions for 20 days

- **Dropped to stretch goal:** hidden-link GNN for sub-tier discovery (from Idea A). Not needed for the core claim.
- **Kept simple:** 2-tier supplier structure; 1 to 2 C-MAPSS subsets; one fixed cost structure plus a sensitivity sweep.
- **Cut line:** if the news layer is not working by day 14, use scripted disruption scenarios taken from documented event timelines and report the news layer as future work. The core result stands either way.

## 8. Deliverables and 20-day plan

**Submission requires two things: a written report and a working link (live demo).** The demo is therefore a core deliverable, not an extra. Deploy early and improve it, instead of building it at the end.

| Days | Work | Output / checkpoint |
|---|---|---|
| 1-2 | Final literature note, define BOM, suppliers, cost parameters, simulator spec, repo setup, download C-MAPSS | Spec doc, repo, data loaded |
| 3-5 | RUL model on FD001, conformal intervals, evaluation | RUL notebook with RMSE, NASA score, coverage |
| 6-8 | Plant simulator and supplier lead-time regime model; baselines P0, P1, P2; start report (intro, related work, method) | Baselines running, first cost tables, report draft started |
| 9-11 | Implement P3 (CVaR/scenario policy), tune, main comparison; **deploy a skeleton app with a public link** | **MVP checkpoint (day 11): P3 vs baselines on scripted disruptions, live link exists** |
| 12-14 | News layer: collect headlines, LLM extraction, severity-to-regime mapping, small labelled evaluation; add to app | News-to-risk pipeline, extraction precision/recall |
| 15-16 | Backtests on real events, ablations, cost-ratio sensitivity; results page in app | Final tables and figures |
| 17-18 | Finish report (6-8 pages), README, reproducible scripts | Report and clean repo |
| 19 | Polish app, test the link from a clean browser and a phone, record a 2-minute backup demo video | Final app, backup video |
| 20 | Buffer, freeze code, rehearse presentation and viva | Final submission |

### Report outline
Abstract; introduction and problem; related work and gap; method (RUL layer, news layer, risk model, decision policies); experimental setup (simulator, baselines, events, metrics); results and ablations; limitations; conclusion; references. Confirm the required format and page limit with the professor.

### Working link: design and deployment
- **Hosting:** Streamlit on Hugging Face Spaces or Streamlit Community Cloud (free, public URL). Free tiers may sleep when idle, so open the link shortly before the evaluation and keep the backup video.
- **Keep it fast and robust:** precompute RUL predictions and news-extraction outputs and ship them as cached files. The app should run the lightweight simulator live but should not need an API key or heavy model at runtime. Pin dependency versions.
- **App pages:** (1) pick a disruption event and cost settings, (2) compare policies P0-P3 on cost, downtime and stockouts, (3) machine view with RUL and its conformal band, (4) news to risk view showing a headline and the extracted event, severity and resulting lead-time distribution, (5) ablations and limitations.
- **Link hygiene:** no private data or keys in the repo; the link must open without login.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Scope creep | Cut line at day 14; GNN stays a stretch goal |
| Bridge layer seen as artificial | Label it semi-synthetic, run sensitivity sweeps, show results hold across parameter ranges |
| News-to-lead-time mapping seems arbitrary | Calibrate to documented delays; show ablation against random risk signal |
| P3 does not beat baselines in every setting | Report honestly where it wins and loses, with cost premium; a well-analysed negative case still impresses |
| LLM API cost or access | Use a small open model or zero-shot classifier on a small headline set |

## 10. Likely questions from professors/judges

- *Is this new?* Joint maintenance-spares optimisation exists. The contribution is dynamic news-derived supplier risk plus calibrated uncertainty plus decision-focused backtests.
- *Is the data real?* RUL data and disruption events are real; the plant, BOM and suppliers are semi-synthetic and labelled so.
- *Why not RL?* Policies are interpretable, need little data, and can be compared directly with classical OR baselines; prior joint work already uses DRL.
- *Does it generalise?* Sensitivity sweeps on costs, lead-time inflation and disruption frequency.

## 11. Resume bullet (fill in X after results)

> Built a lead-time-aware predictive maintenance and sourcing system combining RUL forecasting (conformal intervals) with news-derived supplier disruption risk and robust inventory optimisation; backtested on real disruption events, reducing simulated downtime and total cost by X% versus fixed-schedule and risk-blind baselines.

## 12. Tech stack (suggested)

Python, pandas, scikit-learn / LightGBM or PyTorch (RUL), MAPIE or custom split-conformal, PuLP / Pyomo / OR-Tools (optimisation), SimPy or a custom simulator, an LLM API or open-source zero-shot model (news extraction), matplotlib, Streamlit (live demo, required).

## 13. Datasets (verify availability before committing)

- NASA C-MAPSS turbofan degradation dataset (RUL).
- AI4I 2020 predictive maintenance dataset (optional alternative or second dataset).
- News headlines for chosen events (news archives or GDELT).
- Public disruption proxy for calibration (e.g. NY Fed GSCPI).
- Optional: SupplyGraph benchmark for network structure (stretch goal only).

## 14. Open items

- [ ] Re-run literature check on exact combination before final submission.
- [ ] Confirm report format and page limit, and how the working link will be evaluated, with the professor.
- [ ] Choose the hosting platform for the live link (Hugging Face Spaces or Streamlit Community Cloud).
- [ ] Pick the final 3 to 4 disruption events and the news source.
- [ ] Decide LLM vs zero-shot classifier for extraction.
