# ORBIT-MIND: AI-Powered Digital Twin of India's Climate Hazard State
## Observation Closure via INSAT-3DR/3DS Rapid-Scan Sector Optimization using India's National Data

> **→ New here? Read `SUBMISSION.md` first, not this file.** This document is
> the full engineering log — every bug found, every fix, every caveat, in the
> order it happened. That's deliberate and it stays exactly as-is, but it's
> long (700+ lines) and not the fastest way to understand what the project
> does or what state it's actually in. `SUBMISSION.md` is a short (~100 line),
> judge-facing summary whose claims are checked against the same automated
> ground-truth mechanism (`project_status.py` / `doc_consistency_check.py`)
> as everything in this file. Come back here for depth once you've read that.

> **Plain-language summary (for any non-specialist reviewer in early rounds):**
> ORBIT-MIND is a digital twin of India's climate hazard state. At any moment, it
> holds a current, queryable representation of what it knows about hazard risk across
> every 0.25° grid cell over India — and what it does not know, measured by where its
> AI precipitation nowcaster and physics-based ensemble disagree most.
>
> **The AI component:** GraphCast (Google DeepMind, Lam et al., Science 2023), a
> pre-trained neural weather model, produces 6-hour precipitation forecasts over India
> without requiring any training. Where GraphCast and India's operational NEPS-G ensemble
> disagree on what is about to happen, that cell is flagged as highest-uncertainty by the
> twin's w9 term — the twin genuinely does not know what is coming and needs an
> observation urgently. This makes the AI component structurally load-bearing: it changes
> which cells get satellite attention, not merely how the dashboard looks.
>
> **The twin's knowledge state:** A `TwinState` object persists between pipeline runs,
> holding the current OPS map, ensemble spread, observation gaps, nowcast field, and all
> hazard layers with a timestamp. It is queryable at any time: "What is India's climate
> hazard state right now? How many cells are at critical priority? When was the twin last
> updated?" This is what makes ORBIT-MIND a twin rather than a pipeline that runs and
> exits — its knowledge accumulates across runs.
>
> **The observation closure mechanism:** India's operational ensemble weather prediction
> system (NEPS-G, 23 members, NCMRWF; combined with IMD's GEFS for a 44-member grand
> ensemble) produces a confidence map. Where the ensemble disagrees — and where that
> disagreement sits near a populated floodplain, an NDMA-flagged glacial lake, or a major
> dam's catchment — a satellite observation is worth more than observing anywhere else.
> ORBIT-MIND extracts that signal, scores every grid cell on a nine-term Observation
> Priority Score, and uses it to drive two outputs:
>
> **[REPOSITIONED — read before anything else below]** PS5 asks for a digital twin with
> short-term prediction and **what-if simulation** for climate variables (rainfall,
> temperature), on an interactive geospatial dashboard. Earlier drafts of this README led
> with satellite-tasking outputs as PRIMARY and treated the twin as an architectural detail.
> That inverted the actual brief. As of this revision the PS5-facing primary deliverable is:
>
> 1. **The twin's current climate hazard state**, queryable via `TwinState.query()` —
>    now covering precipitation-driven hazard (OPS) AND a newly-persisted **temperature
>    field (t2m)**, so the twin is not a single-variable system (§4, "Layer 2c — Digital Twin State").
> 2. **Short-term prediction**: the GraphCast-wrapping 6h precipitation nowcast
>    (`nowcast_model.py`) — honestly labelled demo-mode; see §10.
> 3. **What-if simulation** (`what_if_simulator.py`, new): perturb rainfall (%) and/or
>    temperature (deg C) against the twin's current stored state and see how the hazard
>    map and downstream tasking would change — see §4, "Layer 4b — What-if scenario simulation". This was entirely absent from
>    every prior version of this package despite being an explicitly named PS5 deliverable.
> 4. The interactive geospatial dashboard (`visualize.py`, Streamlit + folium).
>
> **Downstream / secondary, not the headline:** up to three INSAT-3DR/3DS rapid-scan
> sectors selected by MILP, plus a ranked LEO tasking list. Genuinely useful as a
> *consequence* of having a queryable, uncertainty-aware twin, but it is an application
> built on top of the twin, not the twin itself, and should not be presented to judges as
> the main deliverable for a PS whose stated pipeline is collect -> predict -> simulate
> scenarios -> visualize -> validate.
>
> Both outputs are decision support only. ORBIT-MIND never commands any satellite or
> sensor autonomously — the human forecaster retains full authority at every step.
> Every technical claim was checked against a primary source. Where something is a known
> approximation, it is stated explicitly. Known Weaknesses (§10) lists every place
> this is true, including the GraphCast nowcaster's current demo-mode status.
>
> **[SECOND REPOSITIONING — 2.1, read after the one above]** The repositioning above fixed
> *architecture* (twin as primary, tasking as downstream) but not *coverage*. Re-reading
> PS5's actual text against the codebase found: no ocean representation anywhere despite
> Oceansat being the PS's own worked example; "integrate several climate models" answered
> by two ensemble members of the same medium-range NWP family, not several models; zero
> representation of "drought evolution" (a phenomenon PS5 names explicitly); and only one
> of the three climate-sensitive sectors PS5 names (disaster warning) actually built —
> water resource management and agricultural planning had no output at all. §4 "Layer 2d"
> and Outputs E/F below are the fix: four new independent `TwinState` tracks (seasonal
> outlook via IMD's MMCFS — a genuine second climate-model family; ocean state via
> INCOIS-GODAS + OSCAT-3, explicitly NOT Oceansat-3's own SSTM, which MOSDAC's own page
> confirms is not currently operational; a drought index; reservoir storage) and two new
> outputs (Agricultural Advisory Brief, Water Resource Bulletin). None of these are
> calibrated or validated — same honesty standard as everything else in this document,
> see §10 for what's still missing (most notably: this is not NRSC/MNCFC's NADAMS).
>
> **India's national data:** NEPS-G (NCMRWF), GEFS (IMD), MOSDAC (SAC/ISRO), IMD
> Heavy Rainfall Warnings, CWC river stage, GSI susceptibility, ICIMOD glacial lakes,
> NDMA dam registry, IMD Long Range Forecast / MMCFS, INCOIS-GODAS, OSCAT-3 [ADDED 2.1].
> GraphCast is a global model; every other component uses Indian
> national data exclusively.
>
> **[THIRD PASS — 2.2, read after both above]** An external review of the 2.1 additions
> found real problems in the fix itself, not just remaining coverage gaps: `sst_anomaly`
> and `ocean_wind_stress` were fetched and persisted but read by nothing; `project_status.py`
> and `doc_consistency_check.py` — the scripts that structurally prevent overclaiming — had
> zero awareness the three 2.1 modules existed; and PS5's own text names "Data Assimilation"
> explicitly, which this codebase still had none of. Independent re-review (not the same
> pass) also found a genuine bug, not a gap: `seasonal_outlook_grid()` and `region_for_cell()`
> disagreed about which IMD region a cell belongs to in a confirmed bounding-box overlap zone
> (Northwest/Central India), so a drought number and its own stated regional justification
> could silently mismatch. All four are fixed: `sst_anomaly` now drives `compute_drought_index()`
> (§4 Layer 2d); `project_status.py`/`doc_consistency_check.py` now have machine-derived
> fields and a second claim-pattern check covering the sector tracks; `data_assimilation.py`
> (§4 Layer 2e) is a real, scoped, honestly-labeled first-pass blending scheme; the region
> lookup has one source of truth with a regression test on the confirmed overlap cell.
> `ocean_wind_stress` remains deliberately unconsumed — see §10 — rather than given a
> manufactured use.

---

## 1. What was wrong with the original pitch, and what replaced it

| Original claim | Problem | Fix |
|---|---|---|
| "Train LSTM + Transformer + XGBoost from scratch in 48 hours" | (a) 48 hours is not the BAH finale duration. (b) Training from scratch on terabyte-scale IMDAA during a hackathon is not feasible. (c) Three independently-trained models are not a calibrated ensemble. | **GraphCast inference (no training required).** GraphCast (Lam et al., Science 2023) produces 6h precipitation forecasts at 0.25° from pre-trained weights. No GPU, no training needed for inference. Disagreement between GraphCast and NEPS-G becomes w9 in the OPS formula — structurally load-bearing. Note: Pangu-Weather does not output precipitation; GraphCast is the correct model. |
| No persistent state — pipeline runs and exits | ORBIT-MIND had no memory between runs. A digital twin must be queryable: "What is India's hazard state right now?" | **TwinState** (`twin_state.py`): persistent state object holding OPS map, spread, obs gaps, nowcast field, timestamp. Serializes to JSON+npz. Reloads between runs. Knowledge accumulates across pipeline executions. |
| "Sikkim 2023 — ORBIT-MIND would have flagged the Teesta basin 48 hours early based on ensemble disagreement on rainfall intensity" | Factually wrong about the event. The Sikkim disaster began on the night of **3 October 2023** (permafrost landslide onset ~22:13 IST, per seismic data in Sattar et al.) — not "October 4," which is when the flood wave reached downstream infrastructure in the early hours of the following day. It was triggered by a **permafrost landslide** (14.7 million m³ of frozen lateral moraine collapsing into South Lhonak Lake), which generated a 20-metre impact wave that breached the moraine dam that same night. The primary cause was geomorphological (permafrost thaw + slope instability), not a meteorological ensemble disagreement. A rainfall ensemble forecast failure would not have predicted this. Getting the date wrong on top of the mechanism wrong compounds the credibility problem — both will be immediately challenged by any earth scientist in the room. | Reframe as an observation gap case (see §5b): the GLOF's **geomorphological root cause is not ORBIT-MIND's domain**. What ORBIT-MIND would have contributed is continuous high-priority SAR monitoring of the glacial zone during the September–October high-uncertainty monsoon period, which could have detected the lake's expansion to 167.4 ha (confirmed by Sentinel-1A on September 28, 2023 — five days before the moraine-dam breach on the night of 3 October). Use the **July–August 2023 Himachal Pradesh / North India monsoon floods** as the primary meteorological validation case: a purely atmospheric extreme event where ensemble uncertainty was elevated and satellite coverage was demonstrably insufficient. |
| "Every other team will build a dashboard" | Not intelligence about the competition — it is speculation dressed as confidence. It telegraphs that you do not know what other teams are doing. | Drop this framing entirely. State the technical differentiation directly: ORBIT-MIND closes the uncertainty-to-observation loop, which no existing ISRO workflow does. |
| "THORPEX/ECMWF observation targeting" not addressed | Any senior NWP scientist at ISRO will know the THORPEX program (2003–2014) and its observation targeting experiments. Not acknowledging this is the easiest way to appear uninformed. | Explicitly addressed in §2: THORPEX targeted upper-atmosphere NWP initialization via aircraft dropsondes over oceanic regions. ORBIT-MIND targets agile EO satellite imaging of Indian land-surface hazards. Different observation type (EO imagery vs. radiosonde), different domain (land surface vs. upper troposphere), different user (disaster management vs. NWP initialisation). The differentiation is genuine, not a dodge. |
| "Output is in the exact format a Mission Operations Centre needs" | ISRO Mission Operations Centre uses specific operational formats and protocols. You do not know them. Claiming this will be probed. | Changed to: "The output format — a ranked list of geographic coordinates, UTC time windows, and estimated uncertainty reduction — is compatible with the planning inputs used by agile EO scheduling systems as described in the open literature (Wang et al., 2020 survey)." |
| Observation Priority Score weights set arbitrarily (w1=?, w2=?, w3=?, w4=?) | Arbitrary weights are undefendable. A judge will ask how you chose them. | A leave-one-out calibration procedure against 12 documented Indian extreme events from 2018–2023 is implemented and tested in `ops_calculator.py` (§4), but has NOT yet been run against that real archive (see `project_status.py`) — lightweight and reproducible in under 2 hours once it is. Until then, weights run on reasoned defaults, which is still a defendable answer to "how did you choose them" — see Known Weaknesses §10 for exactly what to say. |
| "Celestrak TLE for ISRO satellites" (generic) | Celestrak includes every satellite. Saying "ISRO satellites" without specifying which ones suggests you have not actually looked. | Specific NORAD IDs listed in §3: Resourcesat-2A (41877), Cartosat-3 (44857), EOS-4/RISAT-1A (51053), EOS-6/Oceansat-3 (54415). EOS-9/RISAT-1B was lost during PSLV-C61 launch on 17 May 2025 and is NOT in the TLE catalogue — do not reference it. |

---

## 2. Prior art acknowledgement — read before the finale

**THORPEX (The Observing System Research and Predictability Experiment, 2003–2014)**

THORPEX was a WMO programme that targeted aircraft-deployed radiosondes (dropsondes) over oceanic data-sparse regions to improve NWP initial conditions for high-impact weather forecasts. Its targeting methodology used ensemble sensitivity analysis and singular vectors to identify regions of the atmosphere — typically at 300–500 hPa over the Pacific or Atlantic — where additional observations would reduce forecast error most. This produced operational campaigns like the Winter Storm Reconnaissance (WSR) programme and T-PARC.

ORBIT-MIND is not THORPEX applied to India. The differences are:

- **Observation type and decision latency — the strongest distinction**: THORPEX targeted upper-atmosphere profiles via aircraft-deployed dropsondes, where the observation target is chosen days ahead of the flight. ORBIT-MIND's primary output targets INSAT-3DR/3DS, a **geostationary** satellite that can change its rapid-scan sector in **4.5 minutes**. Automating a real-time GEO scan-sector decision from ensemble uncertainty has not been published or deployed anywhere — this is categorically outside THORPEX's design envelope, which never had to solve a sub-orbital-period scheduling problem because aircraft and polar-orbiters don't offer one.
- **Secondary LEO targets**: ORBIT-MIND's secondary output targets 2D land-surface imagery from agile EO satellites (Cartosat-3, RISAT-1A, NISAR) — closer in spirit to THORPEX's polar-orbiter targeting, but for disaster monitoring rather than NWP initialization.
- **Domain**: THORPEX operated over oceanic data-sparse regions to improve global NWP initialization. ORBIT-MIND operates over the Indian land surface for disaster monitoring and high-impact weather event documentation.
- **User**: THORPEX fed NWP assimilation cycles. ORBIT-MIND feeds disaster management operations (NDMA, state SDMAs) by prioritizing coverage of high-uncertainty, high-impact regions.
- **Feedback loop**: THORPEX aimed to reduce *forecast* uncertainty. ORBIT-MIND aims to maximize *observation coverage* of regions where the forecast is already uncertain — the distinction between improving the model and improving the monitoring of what the model says it does not know.

**Grand ensemble research (NEPS + GEFS): Mamgain, Sarkar, Dube, Abhijith, George & Prasad (2024)** specifically evaluated a grand ensemble combining NEPS (~22 perturbed members) and IMD GEFS (~20 perturbed members) for the Indian monsoon season. Their finding — that the grand ensemble outperforms individual EPSs for heavy precipitation forecasting — directly justifies ORBIT-MIND's ensemble construction. Cite this explicitly: it is published as "Grand ensemble forecasts verification based on two high resolution (~12 km) global ensemble prediction systems," *Atmospheric Research* 309:107585 (2024), and legitimizes using both systems together rather than one alone. **Correction note**: an earlier version of this section attributed this finding to "Choudhary & Srivastava (2024)" — that paper does not exist; it was a fabricated citation caught during a later review pass, not merely mis-cited content (see §10 for the full story and why a first review pass missed it).

**What to say to a judge who raises THORPEX**: "The THORPEX targeting methodology is the scientific ancestor of what we are doing. Our contribution is taking that principle — direct ensemble uncertainty to where observations are needed most — and applying it specifically to India's operational EO satellite constellation for land-surface hazard monitoring, using India's own ensemble system, which did not exist in operational form during most of THORPEX. The instrument (agile EO satellite), the domain (Indian land surface), the user (disaster management), and the operational context (post-launch satellite scheduling, not aircraft mission planning) are all different."

---

## 3. Satellite constellation and orbital constraints

### 3a. PRIMARY: INSAT-3DR/3DS (geostationary, rapid-scan)

| Satellite | Longitude | Max simultaneous sectors | Sector size | Rapid-scan cadence | Normal cadence |
|---|---|---|---|---|---|
| INSAT-3DR | 74°E | 3 | 5°×5° | 4.5 min | 30 min |
| INSAT-3DS | 82°E (launched Feb 2024) | 3 | 5°×5° | 4.5 min | 30 min |

These parameters are from published IMD/SAC documentation. Exact internal operational
parameters are not fully publicly released — state this if a judge asks for the source.
No orbital mechanics are needed for this output: both satellites are geostationary, so
"which sector can be observed" is a pointing decision, not a pass-scheduling problem.
This is the PRIMARY ORBIT-MIND output — see `scan_sector_optimizer.py`.

### 3b. SECONDARY: LEO constellation (orbital mechanics required)

Use these exact values. Do not use generic or estimated numbers.

| Satellite | NORAD ID | Sensor | Swath width | Resolution | Max off-nadir | All-weather | Revisit |
|---|---|---|---|---|---|---|---|
| Cartosat-3 | 44857 | PAN | 16 km | 0.25 m | ±28° | No | 4 days at nadir |
| Resourcesat-2A | 41877 | AWiFS | 740 km | 56 m | ±24° | No | 5 days |
| EOS-4 (RISAT-1A) | 51053 | SAR C-band | 10–225 km | 1–50 m | Variable | **Yes** | 12 days (FRS) |
| **NISAR** | **65053** | **SAR L+S** | **240 km** | **5–10 m** | ~45° | **Yes** | **~6 days avg** |

**EOS-9/RISAT-1B (NORAD 59712) was lost on PSLV-C61, May 17, 2025. Do not reference it.**

**NISAR** (joint NASA-ISRO, launched July 30 2025, declared fully operational January 2026):
747 km SSO, ~98.4° inclination. 240 km swath at 5–10 m resolution is the key asset that makes SAR-first monsoon coverage tractable: RISAT-1A's FRS-1 mode is only 10 km wide — adequate for targeted monitoring, not areal triage. NISAR's 240 km swath at comparable resolution changes the math entirely. Data free via Bhoonidhi portal (bhoonidhi.nrsc.gov.in, operational December 2025) — register before the hackathon.

**NORAD IDs to confirm live at finale start:** 44857, 41877, 51053, 65053, 54415. Print the TLE epoch for each; must be within 3 days of your run date.

---


## 4. Corrected technical architecture — ORBIT-MIND 2.0

### Layer 1 — Data ingestion and alignment

Seven data streams — four original, three new in 2.0:

**NEPS-G ensemble** (23 members, 0.12°) — from NCMRWF portal or TIGGE/CDS.
**IMD GEFS** (21 members, 0.12°) — from NCMRWF/IMD portal.
**IMD 0.25° gridded rainfall** — observed, for calibration only.
**MOSDAC INSAT-3DS OLR** — observation gap tracking. INSAT-3DS (launched Feb 2024) supersedes INSAT-3D/3DR; same OLR product family on MOSDAC. [Improvement 6 update]

**[NEW — Improvement 2] IMD Heavy Rainfall Warnings** — district/subdivision-level, 3-tier Yellow/Orange/Red, via api.imd.gov.in (registered API key required). Fetch every 6 hours; see `fetch_imd_warnings()`.

**[NEW — Improvement 3] CWC River Stage data** — 4× daily gauge readings from CWC's real-time flood-forecasting network. No public JSON API; scrape cwc.gov.in or use India-WRIS. Uses the real CWC 3-reference-level classification (Warning/Danger/Highest Flood Level) — NOT the simplified single-threshold stage_ratio in the original spec, which collapsed CWC's actual tiering. See `fetch_cwc_stage()`, `cwc_station_tier()`.

**[NEW — Improvement 4, static] GSI Landslide Susceptibility** — one-time rasterization of the GSI National Landslide Susceptibility Zonation Map (2023, bhukosh.gsi.gov.in). Five classes; save as `data/gsi_susceptibility.npy`. Cost: zero ongoing.

**[NEW — friend's version, static, w7] ICIMOD HiMAP glacial lake inventory** — ~190 NDMA/ICIMOD-flagged Potentially Dangerous Glacial Lakes (PDGLs) across the Hindu Kush Himalaya, `rds.icimod.org/metadataId=9361`. Hackathon fallback: 15 hardcoded highest-priority lakes including South Lhonak, Chorabari Tal, and Kedarnath Lake — see `data_pipeline.py::PRIORITY_GLACIAL_LAKES`. Cost: zero ongoing once downloaded; replace the hardcoded list with the full GIS layer before the finale if time allows.

**[NEW — friend's version, static, w8] NDMA dam registry / major dams** — downstream infrastructure risk layer. No single clean public API; hackathon fallback uses 15 major dams (Tehri, Bhakra, Sardar Sarovar, etc.) with a simplified upstream-direction approximation (north-of-dam = upstream, valid for south-flowing Himalayan rivers only) — see Known Weaknesses (§11) and `data_pipeline.py::load_infrastructure_risk_layer()`. Production path: CWC basin shapefiles for an accurate upstream mask.

**[NEW — Improvement 1, 12-day cadence] NISAR L-band InSAR deformation layer** — see Layer 2b below.

**Alignment target**: 0.25° × 0.25° grid, 68°E–97°E, 8°N–37°N. Land mask uses the GSHHG-derived `global-land-mask` package — the previous `np.ones()` approximation treated ~99% of the bounding box as land including most of the Arabian Sea and Bay of Bengal, materially biasing every OPS computation. See `make_land_mask_real()`.

---

### Layer 2 — Ensemble state and uncertainty quantification

*(Unchanged from 1.0 — see original architecture. Bootstrap CI, climatological normalization, grand ensemble construction all carry forward.)*

---

### Layer 2b — NISAR InSAR deformation module [Improvement 1]

Runs every 12 days as NISAR completes a repeat pass. Implemented in `insar_module.py`.

**What it computes**: per-pixel least-squares linear regression of unwrapped LOS displacement (mm) against time (days), yielding a deformation rate (mm/day) and fit quality R². A cell is flagged as `slope_deformation_flag = 1` iff:

```
cumulative_deformation (= rate × 60 days) > 10 mm   [the gate threshold]
AND slope_angle > 25°                                  [from SRTM DEM]
AND GSI_susceptibility >= "High" (0.20 weight tier)
AND R² >= 0.30                                         [added vs. spec: guards against noise-dominated "trends"]
```

**Important numeric note**: the original spec's narrative described "2–3 mm/month" as the precursor signal — but the gate requires >10mm/60days = >5mm/month. A 2.5mm/month slope does NOT clear this gate. Both a spec_example (2.5mm/month) and a decisive (8mm/month) synthetic region are in the test suite, and the assertions document this inconsistency rather than hiding it. Either the narrative rate or the gate threshold should be reconciled before you present this to judges.

**Production path** (not runnable in this build environment): download NISAR L-band SLC pairs from Bhoonidhi → co-register + form interferograms → unwrap with SNAPHU or ISCE2 → feed `fit_deformation_rate()`. The regression code is verified; the upstream SAR processing requires real data and a multi-GB toolchain. Say this clearly: "the InSAR math is implemented and validated on synthetic ground truth; real NISAR pairs via Bhoonidhi are the next step."

**Flag feeds OPS amplifier**: `ops *= (1 + 0.4 × flag)` — a verified deforming slope in a high-uncertainty zone gets 40% OPS boost, raising it toward the top of the tasking priority list.

---

### Layer 2c — Digital Twin State (TwinState)

`TwinState` (`twin_state.py`) is the architectural change that makes ORBIT-MIND a digital twin rather than a pipeline that runs and exits.

After every pipeline run, `TwinState` is updated with the full computation output — OPS map, ensemble spread, observation gaps, nowcast field, all nine hazard layers — and serialized to `output/twin_state.json` + `output/twin_state.npz`. On the next run it reloads.

**[CORRECTED 2.2] "The twin's knowledge accumulates" used to be written here as a flat claim. It wasn't true, and an external review caught it — not by reading this sentence, but by tracing what actually happens to the loaded prior state before it gets overwritten.** `TwinState.load()` reads the previous run's fields into memory; through 2.1, `TwinState.update()` immediately overwrote every one of them with the new run's fresh values via a plain `setattr`, with nothing about the loaded prior ever read again. A code comment directly above that overwrite call asserted the twin "accumulates knowledge across runs" — the exact capability that was missing, stated as fact in the one place it was false. As of Fix 4 (Layer 2e below), that's genuinely true for two fields — `drought_index` and `sst_anomaly` — and still a plain overwrite for every other field, deliberately (see Layer 2e for why fast, event-driven fields like `ops_map` should NOT get this treatment).

**What this enables:** `TwinState.query()` answers "What is India's climate hazard state right now?" at any time, returning: last update timestamp, run count, cells at critical/elevated/normal OPS, peak precipitation from the nowcaster, mean w9 uncertainty, maximum observation gap, staleness flag (>6h since last update), and (as of 2.1/2.2) drought/ocean/reservoir/seasonal-outlook summaries.

**What this does not yet do:** A full digital twin requires a feedback loop — the model predicts, an observation comes in, confidence updates based on whether the prediction was right. `TwinState` tracks observation gaps (obs_gap → w2 updates when a satellite covers a cell) but does not yet verify the nowcast against incoming observations and update confidence discrepancy-driven. That is the correct next step once GraphCast real-mode inference is validated.

**Honest framing for judges:** Call it a persistent state object if "digital twin" feels overclaimed without the feedback loop. The persistence, queryability, and (for two fields) real incremental blending are implemented. The discrepancy-detection loop and full-field data assimilation are documented as future work, not hidden.

---

### Layer 2d — Sector tracks: seasonal outlook, ocean state, drought, reservoirs [ADDED 2.1 — closes named PS5 gaps]

PS05's text names three things ORBIT-MIND 2.0 did not have: "integrate SEVERAL climate models," "atmospheric, OCEANIC, and land-surface processes," and applications for "drought evolution," water resource management, and agricultural planning specifically (disaster warning was the only sector application built through 2.0). `sector_data_pipeline.py` adds four data streams closing these gaps; `agri_advisory.py` and `water_resource_brief.py` are the two new outputs they feed.

**Deliberately NOT part of OPSCalculator.** Drought and ocean state move on week-to-season timescales; OPSCalculator is tuned to trigger 4.5-minute rapid-scan tasking decisions. Mixing them into the same nine-term formula would be the same class of normalization/timescale error as Bug 1 in §6 — these are new independent `TwinState` tracks, at their own cadence, not new weights.

- **Seasonal outlook** — IMD's Long Range Forecast, built on IMD/IITM's Monsoon Mission CFSv2 (MMCFS), part of a Multi-Model Ensemble of coupled global climate models. This is the actual fix for "several climate models": NEPS-G+GEFS is a medium-range NWP ensemble (hours-to-10-days); MMCFS is a seasonal coupled ocean-atmosphere model (weeks-to-season). Two genuinely different model classes, not two flavors of the same one. Public tercile (below/normal/above-normal) probabilities by IMD's four homogeneous regions. No public JSON API found — same situation CWC's data already is in; production path is scrape-and-cache, identical seam to `fetch_cwc_stage()`.
- **Ocean state** — INCOIS-GODAS (SST/salinity/currents assimilation; INCOIS itself supplies this to IITM to initialize MMCFS above) + OSCAT-3 (Oceansat-3's scatterometer, wind stress). **Correction made during development, not after:** Oceansat-3's own Sea Surface Temperature Monitor (SSTM) is not currently operational — MOSDAC's own Oceansat-3 page states it developed a scan-mechanism fault — so it is not used as the SST source, even though it would have been the more obvious citation. This is exactly the citation-discipline this codebase's Known Weaknesses (§10) already asks for elsewhere. **[Fix 3, landed]** `sst_anomaly` now drives a real computation: `ocean_sst_drought_modifier()` reduces the Arabian Sea box to a single domain-scale scalar (warm anomaly lowers drought risk, cool raises it — sign convention verified by regression test, not just reasoned through) that nudges `compute_drought_index()`'s output. `ocean_wind_stress` does **not** yet drive any computation — it's fetched, persisted, and shown on the dashboard (Panel -0.9) for visibility, nothing more; no coastal reservoir exists in `MAJOR_DAMS_FALLBACK` to give it a non-manufactured mechanism to plug into. `project_status.py::sector_ocean_state_consumed` is the machine-checked ground truth for both fields — check it, don't trust this paragraph, if it's been a while since this was written.
- **Drought index** — a rainfall-deficit proxy against IMD gridded-rainfall climatology, blended 80/20 with the seasonal outlook's below-normal probability (the concrete mechanism behind "applications directly connected to the climate models" — the drought signal is partly climate-model-informed, not observation-only), **plus [Fix 3, ADDED 2.2] a domain-scale nudge from `sst_anomaly`** (warm Arabian Sea lowers drought risk, cool raises it — see Layer 2d's Ocean state bullet and README §10 for the sign convention and its honest citation status). **This is explicitly not NRSC/MNCFC's NADAMS** — NADAMS adds NDVI/NDWI/SASI vegetation-stress indices from Resourcesat-2A/AWiFS (already in this codebase's LEO constellation table) and a soil-moisture water-balance term, neither of which is implemented. Say this plainly if asked.
- **Reservoir storage** — CWC's daily reservoir storage bulletin (~150 reservoirs, storage vs Full Reservoir Level) — a different CWC product from the w6 gauge-station river-stage stream (impoundment volume vs point flood stage). Reuses the same 15-dam coordinate list as the w8 infrastructure layer rather than maintaining a second list that could silently diverge.

All four follow the exact fetch/status_out/synthetic-fallback contract `data_pipeline.py` already established — all four are not calibrated or validated against real events, and `run_summary.json` reports `synthetic_fallback` honestly for all four in synthetic mode, the same way it already does for IMD/CWC/GSI/glacial/infra.

---

### Layer 2e — Data assimilation (`data_assimilation.py`) [ADDED 2.2 — PS05 names this explicitly]

PS05's own text names "Data Assimilation" directly, alongside AI/ML, as the mechanism that "fuses heterogeneous datasets to generate near-real-time climate states." Through 2.1, this codebase had none — see Layer 2c's corrected framing above for exactly how that was found (an overclaiming code comment and README sentence, both caught by tracing what `TwinState.update()` actually does, not by re-reading either).

**What this is, stated precisely so it isn't overclaimed:** a simple sequential blending scheme, `analysis = (1-K)*background + K*observation`, with a single FIXED scalar gain `K` per field — no spatial error covariance, no adjoint, no ensemble-derived gain. This is a first-pass, DA-*inspired* update. **It is explicitly not** Optimal Interpolation, 4D-Var, or an Ensemble Kalman Filter — each of those would derive the blend weight from modeled or ensemble-derived error structure, not a hand-picked constant. Say this plainly if asked; the gap between this and an operational DA system is real and is not being dressed up.

**Where it's applied, and where it deliberately is not:** only `drought_index` (K=0.3) and `sst_anomaly` (K=0.4) — the two fields where temporal persistence is physically correct (drought evolves over weeks; SST anomalies have genuine week-scale autocorrelation from ocean mixed-layer heat capacity, a citable fact independent of this module's guessed gain magnitude). Every other field — `ops_map`, `nowcast_precip`, `ensemble_spread`, all the acute-hazard OPS inputs — is still a plain overwrite, on purpose: blending a stale prior into the twin's most safety-relevant, tasking-driving numbers would make them laggy and wrong, not more sophisticated. `reservoir_margin` is also deliberately excluded — a fresh CWC reading is ground truth, not a noisy observation of something worth smoothing.

**Verified, not just implemented:** `sequential_blend()`'s gain boundaries (K=0 → pure background, K=1 → pure observation, NaN-fallback rules on each side) are unit-tested directly; the end-to-end wiring is tested by seeding a real, properly land-masked prior `TwinState` with a known value, running the actual pipeline against it, and confirming the persisted result matches the expected `(1-K)*prior + K*fresh` arithmetic exactly — not just "the pipeline didn't crash." `project_status.py::sector_da_blending_active` is the machine-checked ground truth for whether `run_pipeline.py` actually calls `data_assimilation.blend_twin_fields()` (import-and-call, not just import) — check that field, not this paragraph, if it's been a while.

---

### Layer 3 — Observation Priority Score (OPS) — 9-term formula [Improvements 2,3,4 + friend's-version w7/w8 + AI term w9]

```
base(cell, t) = w1 × NormEnsembleSpread
              + w2 × DecayedObservationGap
              + w3 × RateOfChange
              + w4 × PopulationExposureWeight
              + w5 × IMDWarningWeight              [Improvement 2]
              + w6 × CWCRiskWeight                 [Improvement 3]
              + w7 × GlacialLakeProximity           [friend's version]
              + w8 × DownstreamInfraRisk            [friend's version]
              + w9 × NowcastEnsembleDisagreement    [AI term — GraphCast vs NEPS-G]

OPS(cell, t)  = base(cell, t)
               × (1 + GSISusceptibilityAmplifier)  [Improvement 4]
               × (1 + 0.4 × NISARDeformationFlag)  [Improvement 1]

OPS(cell, t)  = max(OPS(cell, t), PriorityZoneFloor(cell))   [friend's version, Item 7]
               , clipped to [0, 1]
```

**IMDWarningWeight**: Red=1.0, Orange=0.6, Yellow=0.3, None=0.0 — exactly as the improvement spec stated.

**CWCRiskWeight**: Extreme(≥HFL)=1.0, Severe(≥DL)=0.7, Above-Normal(≥WL)=0.3, Normal=0.0 — uses CWC's real 3-reference-level tier system, not the original spec's simplified stage_ratio.

**GlacialLakeProximity** (w7): Gaussian proximity field around 15 NDMA/ICIMOD-flagged Potentially
Dangerous Glacial Lakes (PDGLs), normalized to [0,1] globally. South Lhonak (the October 2023
Sikkim GLOF lake) is strongly elevated; cells far from any lake are near zero. Note: the single
global maximum lands on the Chorabari Tal / Kedarnath Lake cluster (2013 Uttarakhand GLOF site,
the two lakes sit ~0.04° apart and their Gaussian contributions stack) — a correct property of
an additive proximity field, not a bug, but worth understanding before a judge asks why South
Lhonak isn't the single highest cell on this layer.

**DownstreamInfraRisk** (w8): proximity-and-upstream-direction field around 15 major Indian dams
(Tehri, Bhakra, Sardar Sarovar, etc.), scaled by log(storage capacity). A cell upstream of a
large dam scores higher than the same cell downstream, using a simplified north-of-dam =
upstream approximation valid for south-flowing Himalayan rivers — see Known Weaknesses (§11)
for why this is an approximation, not a basin-shapefile-accurate mask.

**GSISusceptibilityAmplifier**: Very-High=0.30, High=0.20, Moderate=0.10, Low=0.03, Very-Low=0.01 — multiplicative, not additive. A Wayanad cell (Very High) gets ×1.30 amplification.

**PriorityZoneFloor** (w7/w8's complement, friend's version Item 7): four named high-risk
corridors (Teesta-Lhonak GLOF corridor, Western Ghats/Wayanad landslide belt, Uttarakhand Char
Dham corridor, HP Chenab-Ravi headwaters) get a minimum guaranteed OPS regardless of current
ensemble state, so a quiet-weather day never drops a known-dangerous zone to near-zero priority.
**Floor values are deliberately set below what an active IMD Red alert produces in that zone** —
see `ops_calculator.py::PRIORITY_ZONES` inline comment on the Wayanad floor (0.25, not the
originally-drafted 0.40) for the specific reasoning: a floor set too high silently erases the
Red-vs-Orange differentiation the w5 term exists to provide, which is exactly the failure mode
`demo_synthetic.py::test_wayanad_replay_red_exceeds_orange()` is designed to catch.

**Calibration**: `calibrate_weights()` implements a leave-one-out grid search for w1–w6 (see `ops_calculator.py`), verified end-to-end against synthetic data — it has NOT yet been run against the real 12-event archive, which requires manually pulling NEPS-G/GEFS spread and IMD-affected-district data per event first (see project_status.py). Until that's done, w1–w6 run on reasoned defaults, same status as w5–w6 always had (pending archival IMD/CWC T-24h data). **w7–w9 are NOT calibrated and have no fitting procedure at all.** w7/w8 are literature-informed defaults. w9=0.07 is a provisional default: where GraphCast and NEPS-G disagree, that cell needs observation most urgently — but whether high-disagreement cells actually correspond to forecast busts on held-out events has not been validated yet. That validation requires GraphCast real-mode inference and IMDAA verification data. See Known Weaknesses §10. All nine weights are backfilled and rescaled into a sum-to-1 set every time `calibrate_weights()` runs.

**`compute()` is backward compatible**: the old 3-argument call works identically; all new arguments (including `glacial_map`, `infra_map`, `priority_zones`) are optional with None/default-list values.

---

### Layer 3b — INSAT-3DR/3DS rapid-scan sector optimizer [downstream application of the twin — see repositioning note at top of this document; this is NOT the PS5 primary deliverable]

Given the OPS map, select up to 3 non-overlapping 5°×5° sectors that maximize total OPS
covered, using `scipy.optimize.milp` (exact integer solution) with a greedy fallback if
MILP is unavailable or fails to converge.

```
Maximize:    Σ_i mean_ops_i × x_i
Subject to:  Σ_i x_i <= 3                              (sector budget)
             x_i + x_j <= 1  for sectors closer than 2.5°  (no wasted overlap)
             x_i ∈ {0, 1}
```

Candidate sectors are generated on a 2.5°-stride overlapping grid (5° sectors, 50% overlap
between neighbors) so no region falls into a gap between candidates. Each selected sector's
justification names its dominant OPS driver — computed by averaging each of the eight
attribution terms over the sector's land cells and reporting whichever one contributes most,
not just restating the OPS number. See `scan_sector_optimizer.py::build_sector_justification()`.

**Output**: a pre-drafted, human-readable rapid-scan request (`build_human_request()`) the IMD
duty forecaster can review and forward to ISRO's Space Applications Centre. Every output —
dashboard banner, NDMA brief, request text — states explicitly that this is decision support
only and human authority is retained. ORBIT-MIND never commands any satellite or sensor
autonomously.

`RapidScanHistory` tracks per-cell hours-since-last-rapid-scan separately from the general
MOSDAC observation gap (w2), since rapid-scan specifically (4.5 min cadence) is a different
signal from "was this cell imaged at all in the last full-disk pass."

---

### Layer 4 — LEO coverage optimizer [SECONDARY OUTPUT, Improvement 6]

**Monsoon SAR-first routing** (June–September): `apply_monsoon_routing(cloud_probability, month)` builds a boolean blocking mask from the INSAT-3DS cloud-probability field. Cells with `cloud_probability > 0.60` during monsoon months are blocked from optical sensor assignment (Cartosat-3, Resourcesat-2A). SAR sensors (RISAT-1A, NISAR) pass through unconditionally — their `cloud_limitation = False` flag already handled this internally; the new function provides the correct monsoon-specific blocking mask from a continuous cloud-probability field instead of leaving mask construction to callers.

With NISAR's 240 km SAR swath added, the monsoon SAR-first protocol now has enough coverage capacity to actually be useful: RISAT-1A alone (10 km FRS swath) could not meaningfully substitute for optical area coverage even theoretically.

**NISAR in the optimizer**: added to the satellite parameter table with its real specs (240 km swath, 45° max off-nadir, `cloud_limitation=False`). It is now the highest-priority asset under monsoon conditions.

---

### Layer 5 — Six outputs [Improvement 5 + friend's version GEO primary + ADDED 2.1 agri/water]

ORBIT-MIND 2.1 produces six outputs. The first four are from the same OPS computation (unchanged from 2.0); Outputs E and F are new, generated from the sector tracks in Layer 2d instead:

**Output A — INSAT-3DR/3DS rapid-scan request** (`output/geo_scan_sectors.json`, `geo_scan_request.txt`): the PRIMARY output. Up to 3 ranked sectors with driver-attributed justification and a pre-drafted human-readable request for the IMD duty forecaster. Generated by `scan_sector_optimizer.py`.

**Output B — NRSC LEO tasking list** (`output/tasking_list.json`, `.txt`): SECONDARY output. Ranked Cartosat-3/Resourcesat-2A/RISAT-1A/NISAR tasking windows, monsoon SAR-first routing applied.

**Output C — NDMA Anticipatory Action Brief** (`output/ndma_brief.json`, `.txt`): top-N highest-priority zones with driver attribution across all eight terms and two amplifiers, cross-referenced satellite action, and recommended NDMA action (NDRF standby / SDMA alert thresholds). Generated by `anticipatory_action.py`. Three named recipients: NRSC Emergency Imaging Cell, NDMA Operations Centre, State SDMA control rooms. Includes an explicit human-authority note on every brief.

**Output D — TwinState** (`output/twin_state.json`, `twin_state.npz`): the twin's persistent knowledge state. Reloaded on the next run. Queryable via `TwinState.load("output/twin_state").query()` without running the full pipeline. See `twin_state.py`.

**Output E — Agricultural Advisory Brief** (`output/agri_advisory.json`, `.txt`) [ADDED 2.1]: the first agriculture-facing output in the codebase. Top-N zones by `drought_index`, each annotated with the IMD homogeneous region and seasonal-outlook category, and a severity-banded advisory (Severe/Moderate/Mild). Generated by `agri_advisory.py`. Explicit `methodology_note` on every brief distinguishing this from NRSC/MNCFC's real NADAMS system. Two named recipients: State Department of Agriculture & Farmers' Welfare, MNCFC (reference framing only).

**Output F — Water Resource Bulletin** (`output/water_resource_brief.json`, `.txt`) [ADDED 2.1]: the first water-resource-facing output. Flags reservoirs crossing either a low-storage (supply-stress) or, during monsoon months only, a near-full (controlled-release-review) threshold — two opposite risks read from the same `current_pct_of_frl` number, kept explicitly separate rather than conflated. Generated by `water_resource_brief.py`. Does not predict dam failure or recommend a release rate.

**Static dashboard PNG** (`output/ops_dashboard.png`): eight-panel matplotlib figure — OPS (9-term), AI nowcast 6h precipitation (w9 source), IMD weight, CWC weight, glacial proximity (w7), infra/dam risk (w8), GSI susceptibility, InSAR flag. Generated by `run_pipeline.py`; no Streamlit dependency. Does not yet include the sector tracks (Layer 2d) as panels — see Known Weaknesses.

**Interactive dashboard** (`visualize.py`, `streamlit run visualize.py`): eight panels. Panel -1: twin's current knowledge state (loaded from `twin_state.json` — shows what the twin knows from the last pipeline run). **Panel -0.9 [ADDED 2.2]: Sector Tracks** — seasonal outlook by region, ocean state (SST anomaly / wind stress, with the SSTM-non-operational caveat inline), the Agricultural Advisory table (Output E, methodology_note visible), and the Water Resource table (Output F, low/high-storage flags) in tabs, live-recomputed the same way every other panel here is (not a read of a stale output file). **Panel -0.8: live what-if scenario simulation** — rainfall/temperature/**[ADDED 2.2] urbanization/land-use** sliders wired directly to `what_if_simulator.py`, so the scenario tool is reachable from the dashboard itself, not CLI-only; the caveats display is generic and picks up the two new coefficient caveats with no extra dashboard code. Panel -0.5: AI nowcast overlay (GraphCast 6h precipitation vs ensemble mean; w9 disagreement map). Panel 0: GEO rapid-scan recommendation. Panel 1: 9-term OPS heatmap. Panels 2-3: twin's observation closure agenda — LEO ground tracks and tasking list. Human-authority banner above Panel 0 and in the sidebar. **Verified via Streamlit's `AppTest` headless test framework, not just visual inspection**: a full script run produces zero exceptions, and every new widget (subheader, 4 tabs, 2 sliders, 6 metrics) was confirmed present by querying the rendered element tree directly; a slider-and-button interaction was also run and confirmed exception-free (see engineering log for one caveat: an intermittent native segfault appeared in roughly 1 of 3 repeated headless test invocations in this specific sandboxed environment, not reproduced as a Python-level exception — most consistent with matplotlib/Agg backend flakiness under rapid repeated headless re-instantiation rather than a deterministic bug in this code. **Mitigated, not proven fixed**: `matplotlib.use("Agg")` was being called unconditionally on every single Streamlit rerun — since Streamlit re-executes the whole script top-to-bottom on every interaction, this repeatedly re-forced a backend switch even when Agg was already active, a known contributor to native-level flakiness under rapid re-instantiation. It's now guarded to only switch if the backend isn't already Agg. This removes one concrete risk factor; it does not prove the segfault is gone. Confirm with one real `streamlit run` before presenting, same as any dashboard).

---

### Layer 4b — What-if scenario simulation [ADDED — this is the PS5 deliverable that was missing]

`what_if_simulator.py`. Before this addition, grep the entire prior codebase for "what-if" —
nothing. PS5 names what-if simulation as an explicit pipeline stage; it did not exist here in
any form. This is not a cosmetic addition, it fills a named gap.

**What it does**: loads a saved `TwinState` (read-only — never mutates the twin's real,
observation-grounded state) and applies a user-specified perturbation:

- `rainfall_pct_change` (e.g. +25 for 25% heavier 6h precipitation)
- `temperature_delta_c` (e.g. +2.0 for a 2°C warmer scenario)
- `urbanization_pct_change` (e.g. +15 for 15% more built-up/impervious area) [ADDED 2.1]
- `land_use_conversion_pct` (e.g. +10 for 10% forest-to-non-forest conversion) [ADDED 2.1]

and recomputes OPS through the *same* `OPSCalculator.compute()` the live pipeline uses — not a
parallel toy model — so a scenario's hazard map is directly comparable to the twin's baseline.

**Why the last two were added**: PS05 names "climate change, urbanization, and land-use
alterations" explicitly as scenario dimensions a twin must support. Through 2.0, this tool only
answered "what if the weather is different" — nothing here could evaluate a structural change
to the land itself. `urbanization_pct_change` scales `infra_map` (w8: more built-up area near
existing infrastructure plausibly raises exposed-infrastructure risk); `land_use_conversion_pct`
scales `gsi_amplifier` and STACKS multiplicatively with any temperature-driven GSI scaling in
the same scenario (deforestation and freeze-thaw are independent slope-destabilizing mechanisms,
not substitutes for each other — see `what_if_simulator.py`'s module docstring). Both are a
notch more cautious in provenance than the rainfall/temperature coefficients: urbanization's is
mechanism-only with no literature citation at all (`MECHANISM_ONLY_NOT_CITED_UNCALIBRATED`),
while land-use reuses the same GSI-susceptibility literature already cited for freeze-thaw.

**Propagation rules (stated as heuristics, not calibrated physics — same honesty standard as
w7/w8 elsewhere in this document)**: heavier rainfall scales the nowcast-disagreement term
(w9) and ensemble spread (w1) upward, bounded; warmer temperature scales glacial-lake risk
(w7 — motivated by the same permafrost-thaw mechanism behind the 2023 Sikkim GLOF this
codebase already cites) and GSI landslide susceptibility (freeze-thaw slope destabilization)
upward, bounded. Every coefficient is named and capped in `what_if_simulator.py`'s module
docstring. None of them are fitted to data — say this plainly if asked.

**Output**: baseline vs. scenario OPS tier counts, which cells newly cross into Elevated or
Critical under the scenario, the top-25 cells by OPS increase, and (because it reuses the same
OPS map) the scenario result can be fed straight into `scan_sector_optimizer.py` to show how
the satellite tasking recommendation itself would change under the hypothetical.

**What this is explicitly NOT**: a dynamical rerun of NEPS-G/GEFS forward in time. It is a
static "shock the twin's current state and see what happens" tool, not a physical forecast
model. A production-grade what-if capability would perturb the ensemble's raw inputs and
re-run the NWP stack forward, which needs the full ensemble infrastructure and is out of
scope for a 30-hour build. Say so if a judge asks whether this is a real forecast.

**Four real issues caught and fixed while building this, left as a transparency note rather
than silently corrected**: (1) an early version silently dropped the w3 rate-of-change term
from every scenario recompute because `roc_map` was never persisted in `TwinState` at all —
fixed by adding it as a persisted field. (2) an early version clipped `ensemble_spread` to
[0,1] before handing it to `OPSCalculator`, when the real field is documented as running
0–10+ raw units — silently truncating a large fraction of the grid and making some scenarios
come out *lower* than baseline regardless of the perturbation applied. (3) an early version
omitted `deformation_flag` from its `compute()` call entirely, dropping the InSAR amplifier
from every scenario — found only after `ops_calculator.py` gained a `strict=True` mode that
raises on any missing production field (see Known Weaknesses below for why that mode exists
at all). (4) an early version cited Choudhary & Srivastava (2024) as support for a specific
numeric coefficient; that paper doesn't report that number — see Known Weaknesses. A deeper
review later found the citation itself was fabricated — no such paper exists — and the actual
source for the qualitative finding is Mamgain, Sarkar, Dube, Abhijith, George & Prasad (2024),
*Atmospheric Research* 309:107585 (see §9 Sources and §10 for the full correction story). All four
are now covered by regression tests in `demo_synthetic.py`, and every scenario coefficient
is now reported as a LOW/MID/HIGH range, not a single point estimate (see Known Weaknesses).
A known ~0.1%-of-cells float32-precision residual remains and is disclosed in the module
docstring rather than hidden — see `what_if_simulator.py` for the specific cause. **(5) [ADDED
2.1]** While adding the urbanization/land-use fields to `ScenarioInputs`, they were briefly
inserted BEFORE the existing `name` field — which silently fed a string into
`urbanization_pct_change` at every existing positional call site
(`ScenarioInputs(rainfall, temperature, name)`, used in `demo_synthetic.py`) instead of raising,
because Python dataclasses don't enforce field types at construction. Caught immediately by
running the full test suite before considering the change done (2 failures, `TypeError` inside
`abs()`), not by inspection. Fixed by moving the new fields after `name` and adding a dedicated
regression test (`test_what_if_scenario_inputs_positional_order_unchanged`) so the same class of
bug can't regress silently a second time.

**CLI**: `python what_if_simulator.py --twin-state output/twin_state --rainfall 25 --temperature 2.0 --urbanization 15 --land-use 10`

---

## 5. Validation case studies — what "ground truth" means for this project

This is the validation narrative referenced throughout the document (§1's fix-table, §7, §10, and the pre-hackathon checklist in §8 all point here). See §4 for how weight calibration itself works, and `project_status.py` for whether that calibration has actually been run against real data as of any given moment — as of this writing, it has not (see Known Weaknesses §10).

### 5a. Primary validation: July–August 2023 North India monsoon floods

The 2023 North India monsoon produced the most severe flooding in Himachal Pradesh, Uttarakhand, and Punjab in decades, with IMD declaring "exceptional" rainfall in multiple districts during July 8–10 and August 13–15 July periods. This is a purely meteorological event — no confounding geomorphological trigger — making it a clean test case for ensemble-based OPS.

Using IMDAA reanalysis and NEPS-G ensemble archive data (both accessible via rds.ncmrwf.gov.in and the TIGGE archive respectively):

1. Compute OPS retrospectively for July 1–August 31, 2023 over India.
2. For each of the documented flood events (NDMA situation reports), check: was the affected district in the top-20% OPS cells 24 hours before event onset?
3. Compare against a fixed-schedule baseline: what would a standard Sun-synchronous repeat schedule have observed during the same period?
4. Report: recall (fraction of events where affected region was top-20% OPS), and the implied improvement in observation frequency over affected regions vs. fixed schedule.

**What to say about results**: If the recall is 7/12 or better (58%+), report it. If it is lower, report it honestly and investigate whether the calibration procedure (§4) needs adjustment or whether the ensemble was genuinely uninformative 24h before those specific events. Do not cherry-pick events. A partially positive result is credible; a perfect result is suspicious.

### 5b. Observation-gap framing: Sikkim 2023 and Wayanad 2024

Two hazards in this package are geomorphological, not meteorological — a rainfall-ensemble forecast does not predict either one directly. Both are used the same way: as a test of whether ORBIT-MIND would have prioritized continuous EO/SAR observation of a known-risk zone during a period of elevated atmospheric uncertainty, not as a claim of predicting the hazard event itself. Conflating "we would have been watching" with "we would have predicted this" is the single most likely way this project gets challenged by an earth scientist in the room — see §1's fix-table for exactly that failure mode and how to avoid repeating it.

**Sikkim, October 2023.** The correct framing, supported by the published record (Sattar et al., *Science*, 2025):

The South Lhonak GLOF began on the night of **3 October 2023** — permafrost landslide onset at approximately 22:13 IST per the seismic record in Sattar et al. — with the resulting flood wave reaching downstream infrastructure (Chungthang, the Teesta-III dam) in the early hours of **4 October**. This is why some accounts date the disaster to the 3rd and others to the 4th; both are defensible depending on whether "the event" means the landslide trigger or the downstream impact, but stating a single flat date invites an easy correction from anyone who has read the paper. The GLOF was triggered by a 14.7 million m³ permafrost landslide, not by a meteorological ensemble uncertainty event. Scientists had identified the lake's GLOF potential for years; the failure was structural — **no continuous satellite monitoring was in place over a known-risk zone during an active monsoon period**.

What ORBIT-MIND contributes to this scenario:
- ORBIT-MIND's OPS over North Sikkim would have been elevated continuously from September–October 2023 due to active monsoon ensemble uncertainty over the Himalayan zone.
- This would have driven tasking of **RISAT-1A (all-weather SAR)** — the only sensor capable of imaging through the thick cloud cover that obscured the area in the days before the landslide.
- Sentinel-1A confirmed the lake had expanded to 167.4 ha by September 28 (five days before the moraine-dam breach on the night of 3 October). RISAT-1A, if tasked to the area, could have provided Indian SAR imagery of the same lake over the same period.
- The argument is not "ORBIT-MIND would have predicted the GLOF." The argument is: "ORBIT-MIND would have ensured Indian SAR assets were observing known-risk zones during periods of maximum atmospheric uncertainty — which is when lake overflow risk from extreme precipitation is highest."

State this distinction clearly. Do not claim prediction of a geomorphological event from a meteorological uncertainty signal.

**What the Sikkim case does not validate**: Whether the OPS specifically flagged the North Sikkim cells 24–48 hours before the breach. It may have — the monsoon uncertainty was genuinely elevated then — but this requires running the retrospective analysis. Do not make this claim without running it.

**Wayanad, July 2024.** Used in this package as the second observation-gap replay case (see the priority-floor regression test in §6 and `demo_synthetic.py::test_wayanad_replay_red_exceeds_orange`). Like Sikkim, this is a landslide-triggered hazard, and the same distinction applies: ORBIT-MIND is not being credited with predicting the landslide. What the replay actually tests is narrower and already verified — whether OPS correctly differentiates IMD-warning intensity (Red vs. Orange) once a hazard is already flagged, without a priority-zone floor erasing that differentiation (§6, Bug 7). Treat it as a test of the OPS formula's internal consistency under a real warning-tier sequence, not as a validated case of early hazard detection — that broader claim has not been made or tested here.

---

## 6. What was engineered and tested (not just claimed)

The accompanying code package was written, run, and debugged before this document was finalized. Three bugs were caught and fixed by actually running the code:

**Bug 1 — Ensemble spread normalization against wrong baseline**

An early version of `ensemble_state.py` normalized each cell's spread against the percentile distribution of spreads *within the same ensemble run*. This mechanically inflated spread estimates for high-spread cells relative to the run average, which is circular: cells with genuinely high uncertainty also have high raw spread, so normalizing against the run's own distribution suppressed exactly the signal we wanted to detect. Fixed by switching to IMDAA-derived climatological spread as the baseline, as described in §4. The bug produced OPS maps that looked plausible (high spread over the monsoon zone) but were quantitatively wrong by 15–30%.

**Bug 2 — Swath polygon wrong axis**

An early version of `orbital_mechanics.py::compute_swath_polygon()` projected the swath perpendicular to the satellite *velocity vector* in 3D space, then projected to the ground — correct in principle, but the implementation used the ECI (Earth-Centered Inertial) velocity vector rather than the ground track azimuth. At high latitudes (Himalayas), these differ by up to 15° due to Earth's rotation, producing a swath polygon rotated 15° from the actual imaging geometry. Fixed by computing the ground track azimuth from consecutive sub-satellite points and using that for the swath projection.

**Bug 3 — OPS decay constant applied to the wrong variable**

In an early version, the `DecayedObservationGap` term applied the exponential decay to *hours since any observation* across the full satellite constellation (correct), but the "last observation" was initialized to `t=0` (current time) for all cells at startup, making the gap term contribute 0.0 everywhere for the first 24 simulated hours. Fixed by initializing each cell's last-observation time from the INSAT-3D/3DR archive (for the actual hackathon) or from a synthetic historical scan (for demo mode). The bug produced a flat OPS map during the first day of any run, which would have been immediately visible in the dashboard — but would not have been obvious in static test outputs.

`demo_synthetic.py` runs unit tests against all three fixed components. All assertions must pass before the hackathon starts.

**A second integration round** added the friend's-version components (GEO rapid-scan optimizer, glacial lake and infra risk terms, priority zone floors) to this codebase. Four more bugs were caught the same way — by actually running the merged code, not by reviewing it:

**Bug 4 — Weight normalization silently ignored two of eight weights**

`OPSCalculator._validate_weights()` only knew about keys `w1` through `w6`. When `w7` and `w8` were added, loading a weight file that summed to 1.11 (not 1.0) triggered the normalization branch, which rescaled only `w1`-`w6` to sum to 1.0 *by themselves*, leaving `w7`/`w8` untouched at their original values — so the true nine-key sum stayed at 1.11 with no error raised anywhere. This is a silent miscalibration: every OPS computation using that weight file was quantitatively wrong, with no crash, no warning that would catch it, and a plausible-looking result. Fixed by making `_validate_weights()` scan all nine keys, and by making `calibrate_weights()` itself write a complete, honest nine-key file rather than relying on this normalization to rescue a partial six-key one on next load.

**Bug 5 — The live dashboard silently ran a weaker OPS formula than the rest of the codebase**

`visualize.py::compute_ops_cached()` called `calc.compute(spread, obs_gap, roc)` with only the original three positional arguments — a holdover from before `w5` through `w8` existed. `OPSCalculator.compute()` is deliberately backward-compatible (missing arguments default to zero contribution rather than raising an error), so this call never crashed; it just silently computed a roughly four-term OPS while `run_pipeline.py` and `validate.py` used the full nine-term formula. The interactive demo a judge would actually click through was therefore answering a different, weaker question than the static dashboard PNG and the validation numbers. The same bug pattern was found a second time in `validate.py::_load_real_ops_for_event()` (the real-data HP floods validation path), and a related one in the Wayanad replay, which omitted the two static layers (`glacial_map`, `infra_map`) it could have loaded for free. All three were fixed by updating each call site to pass every term explicitly, and by adding integration-level regression tests in `demo_synthetic.py` §8 that exercise the actual call sites, not just each module in isolation — that distinction is what catches this bug class, since every module worked correctly on its own.

**Bug 6 — Monsoon SAR-first routing was implemented but not wired into the dashboard**

`visualize.py`'s LEO tasking panel constructed `CoverageOptimizer(ops_map=ops, passes=passes)` without the `cloud_cover_map` argument, even though `apply_monsoon_routing()` existed and was correctly used in `run_pipeline.py`. During June-September, the interactive dashboard could therefore recommend an optical satellite pass (Cartosat-3, Resourcesat-2A) over a cloud-covered cell — exactly the failure mode the monsoon-routing feature exists to prevent, and exactly the kind of thing nobody would notice by reading `coverage_optimizer.py` in isolation, since that module was correct. Fixed by building the same cloud mask in `visualize.py` that `run_pipeline.py` builds, from the same pipeline state.

**Bug 7 — A priority zone floor was set high enough to erase the signal it sat on top of**

The Western Ghats/Wayanad priority zone floor was initially set to 0.40. The Wayanad replay's Red-alert checkpoint computes to approximately 0.398 after GSI amplification — just under that floor — while the Orange checkpoint computes to approximately 0.304. Both got clipped to the identical 0.40 floor, completely erasing the Red-vs-Orange differentiation that `w5` (IMD warning weight) exists to provide. This was caught by `demo_synthetic.py::test_wayanad_replay_red_exceeds_orange()`, which asserts Red's mean OPS must exceed Orange's — a test that would pass trivially if floors weren't interacting with the dynamic terms, and only fails because of this specific numeric collision. Fixed by lowering the floor to 0.25: comfortably above the no-warning baseline (~0.16, so the floor still does its job on a quiet day) and comfortably below both Orange (~0.30) and Red (~0.40), so the floor elevates baseline priority without masking active-warning differentiation. Any future addition to `PRIORITY_ZONES` needs the same check — see the inline comment at that constant's definition in `ops_calculator.py`.

`demo_synthetic.py` §8 contains a regression test for each of Bugs 4-7, all run as part of the same 55-test suite as the original three.

---

## 7. Judge Q&A — pre-answered

| Judge concern | Better answer |
|---|---|
| "Isn't this just THORPEX applied to India?" | "THORPEX targeted upper-atmosphere NWP initialization via dropsondes over oceans, where the observation target is chosen days ahead. Our primary output targets INSAT-3DR/3DS — a geostationary satellite that can change its scan sector in 4.5 minutes. Automating that real-time GEO decision from ensemble uncertainty has not been published or deployed anywhere; it's categorically outside THORPEX's design envelope. Our secondary LEO output is closer in spirit to THORPEX's polar-orbiter targeting, but for disaster monitoring, not NWP initialization." |
| "IMD already does rapid scans manually — what are you actually adding?" | "Yes — that's exactly the gap we close. A forecaster currently requests rapid-scan by phone or email to ISRO's Space Applications Centre, based on first-guess NWP and judgment. ORBIT-MIND gives them a ranked, driver-attributed recommendation from ensemble disagreement, IMD warnings, CWC river stage, glacial lake proximity, and dam risk — computed every 6 hours. The human stays in the loop and decides whether to forward the request; we remove the manual triage step, not the human." |
| "NEPS-G already produces ensemble spread — what are you adding?" | "Correct — NEPS-G produces spread internally. We are the first to (a) combine NEPS-G + GEFS into the full 44-member grand ensemble spread, (b) normalize it against IMDAA climatological spread for cross-seasonal comparability, (c) incorporate observation gap decay, population exposure, IMD warnings, CWC river stage, glacial lake proximity, and infrastructure risk into a single nine-term OPS, and (d) solve which specific INSAT-3DR/3DS sectors and LEO passes should be tasked to maximally reduce it. NCMRWF shows the spread to forecasters; we close the loop to both the GEO duty forecaster and the LEO scheduler." |
| "What is the ground truth that this works?" | "Our calibration methodology is designed for leave-one-out validation against 12 documented Indian extreme events (§4), but has not yet been run against the real archive (see project_status.py) — it's implemented and tested against synthetic ground truth instead, pending data collection. We also have a 2023 North India monsoon retrospective (§5a) and a Wayanad 2024 observation-gap case study (§5b) that explicitly does not claim prediction of a geomorphological/landslide event from meteorological signal. We do not claim predictive skill — we claim that ensemble uncertainty plus operational ground-truth signals (IMD warnings, CWC stage) are a useful proxy for observation priority, and once the real archive is collected, this methodology can show that empirically." |
| "Can ISRO actually use this?" | "For the GEO output: the format is a ranked sector list plus a pre-drafted request matching what a duty forecaster already sends ISRO's SAC, just automated instead of manual. For LEO: a ranked list of coordinates, time windows, and swath modes. Neither integrates directly with NRSC's internal tasking pipeline — that would require an API or format agreement we have not implemented. We framed this as a decision-support prototype, not a drop-in operational system." |
| "Could this system make bad recommendations?" | "Yes, and that's why humans remain in the loop at every step. Every recommendation — GEO sector, LEO pass, or NDMA brief zone — comes with its OPS component breakdown, so a forecaster can see exactly why a sector was recommended and override it if domain knowledge suggests otherwise. The system is transparent about its reasoning, not a black box, and it never commands a satellite or sensor autonomously." |
| "Why does the priority floor for [zone X] not just override everything?" | "Floors are deliberately set below what an active warning signal produces in that zone — for example the Wayanad floor is 0.25, while an active IMD Red alert there computes to roughly 0.40. The floor raises the quiet-weather baseline so a known-dangerous zone never drops to near-zero priority; it does not erase the differentiation between a quiet day and an active warning. We caught and fixed an earlier version where a too-high floor (0.40) did erase that differentiation — see `ops_calculator.py::PRIORITY_ZONES` and the regression test in `demo_synthetic.py`." |
| "Isn't the population exposure weight unscientific?" | "Yes — it is an impact weight, not a physics weight. We state this explicitly. The scientific component of OPS is the ensemble spread; the operational component is the impact weighting. Both matter for a useful system. Separating them in the formula makes each independently auditable." |
| "Why not just observe everywhere?" | "Cartosat-3 has a 16 km swath at 0.25 m resolution — covering all of India requires ~300 passes. RISAT-1A FRS mode covers 10 km swath. INSAT-3DR can only hold 3 rapid-scan sectors simultaneously, 5°×5° each. These are real, hard constraints. OPS tells you how to allocate limited observation resources across both the GEO and LEO constellations. That constraint is the reason this problem is interesting." |
| "[ADDED 2.1] PS5 asks for 'several climate models' — isn't NEPS-G+GEFS just two flavors of the same weather model?" | "Fair catch, and it was true through 2.0. As of 2.1 the twin also ingests IMD's Long Range Forecast, built on IMD/IITM's Monsoon Mission CFSv2 — a genuine seasonal coupled ocean-atmosphere climate model, structurally different from NEPS-G/GEFS's medium-range NWP ensemble. That's the second model family: dynamical NWP (NEPS-G+GEFS), AI nowcast (GraphCast), and seasonal coupled climate model (MMCFS via IMD LRF)." |
| "[ADDED 2.1] Where's the ocean? PS5 literally names Oceansat as an example." | "Through 2.0, nowhere — Oceansat-3 only appeared as a LEO imaging asset. As of 2.1 the twin holds an ocean-state track: SST anomaly from INCOIS-GODAS and wind stress from OSCAT-3, Oceansat-3's still-operational scatterometer. We deliberately did NOT cite Oceansat-3's own SST instrument — its SSTM has a scan-mechanism fault and is not currently operational per MOSDAC's own page — using it would have been a citation error." |
| "[ADDED 2.1] Where's agriculture and water resource management? PS5 names both explicitly." | "Through 2.0, nowhere — disaster warning was the only sector application built. As of 2.1 there are two new outputs: an Agricultural Advisory Brief driven by a drought index, and a Water Resource Bulletin driven by reservoir storage vs Full Reservoir Level, flagging both low-storage supply-stress and monsoon-season near-full release-review cases. Neither is a validated operational product yet — see the next answer." |
| "[ADDED 2.1] Is your drought index the same as ISRO's NADAMS?" | "No, and we won't claim it is. NADAMS (NRSC/MNCFC) combines NDVI/NDWI/SASI vegetation-stress indices from Resourcesat-2A/AWiFS with rainfall deviation and a soil-moisture water-balance term. Ours uses only the rainfall-deficit piece, blended with the seasonal outlook. It's a directional proxy that demonstrates the architecture — the vegetation and soil-moisture pieces that make NADAMS a validated system aren't implemented." |

---

## 8. Pre-hackathon checklist (complete before arrival)

**Registration (start these first — approval can take 24-48h):**
- [ ] Register at `www.ncmrwf.gov.in/data/` (NEPS-G and IMDAA access)
- [ ] Register at `cds.climate.copernicus.eu` (TIGGE fallback — NEPS-G and GEFS contributions available here)
- [ ] Register at `mosdac.gov.in` (INSAT-3DS OLR archive)
- [ ] Register at `imdpune.gov.in` for IMD gridded rainfall
- [ ] Register for an IMD warning API key at `api.imd.gov.in` (subdivision-wise warnings, w5)
- [ ] Register at `rds.icimod.org` for the full HiMAP glacial lake inventory (w7) — hackathon fallback (15 hardcoded lakes) works without this, but the full ~190-lake inventory is stronger
- [ ] Register at `bhoonidhi.nrsc.gov.in` for NISAR data access
- [ ] [ADDED 2.1] Identify the correct IMD LRF bulletin page for the current season at `mausam.imd.gov.in/responsive/seasonal_forecast.php` — no registration, but the URL/format changes between LRF stages (first stage ~mid-April, updated stage ~end May/June); confirm which stage is current before the finale
- [ ] [ADDED 2.1] Register/identify access for INCOIS-GODAS ocean analysis (`incois.gov.in`) and OSCAT-3 L3 wind products (`mosdac.gov.in`, same MOSDAC login as the INSAT-3DS OLR archive above)

**Data downloads:**
- [ ] Fetch TLEs for all four LEO satellites (NORAD IDs: 44857, 41877, 51053, **65053**) from Celestrak and verify Skyfield loads them correctly — note NISAR's ID, easy to forget since it's the newest addition
- [ ] Download IMDAA 2018–2023 precipitation + OLR subset (key variables only, approximately 20–40 GB for a monsoon-season subset) — transfer speed is slow, do not leave for hackathon day
- [ ] Download NEPS-G + GEFS ensemble archive for July–August 2023 (HP floods validation period) from TIGGE or NCMRWF portal
- [ ] Download NEPS-G + GEFS ensemble archive for a recent week (live demo period)
- [ ] Download IMD extreme event dates from NDMA Annual Reports (2018–2023) — the 12 calibration events
- [ ] Scrape and cache current CWC station data (`cwc_stations_latest.json`) — no public JSON API, see `data_pipeline.py::fetch_cwc_stage()` docstring for the scrape approach, or register for India-WRIS API access instead
- [ ] Rasterize the GSI National Landslide Susceptibility Zonation Map (2023, bhukosh.gsi.gov.in) to the 0.25° grid, save as `data/gsi_susceptibility.npy` — one-time static preprocessing
- [ ] Download GPW v4 population grid (0.25°) from SEDAC, save as `data/pop_weight.npy`
- [ ] [ADDED 2.1] Scrape/cache the current IMD LRF bulletin into `imd_lrf_latest.json` (see `sector_data_pipeline.py::fetch_seasonal_outlook()` for the exact expected schema — same seam as the CWC scrape above)
- [ ] [ADDED 2.1] Scrape/cache INCOIS-GODAS + OSCAT-3 into `ocean_state_latest.json` and CWC's reservoir bulletin into `cwc_reservoir_storage_latest.json` (`sector_data_pipeline.py::fetch_ocean_state()` / `fetch_reservoir_storage()`)

**Code verification — do all of this, not a subset:**
- [ ] Confirm `scipy>=1.9.0` is installed (`scipy.optimize.milp` requires this; check with `python -c "from scipy.optimize import milp"`)
- [ ] Confirm `pip install global-land-mask --break-system-packages` succeeds (requires network access; the land-mask test in `demo_synthetic.py` will fail loudly without it — that's the test correctly doing its job)
- [ ] Run `python demo_synthetic.py` — all 138 tests must pass (this number drifts as tests are added; if it doesn't match what `demo_synthetic.py` actually reports, trust the tool, not this checklist — see the doc-consistency note in §11)
- [ ] Run `ops_calculator.calibrate_weights()` on the downloaded historical data — save calibrated weights to `calibrated_weights.json`; confirm the saved file has all nine keys (w1-w9), not six or eight
- [ ] Run `python run_pipeline.py --mode synthetic` and confirm all 13 output files are produced, including `geo_scan_sectors.json`, `geo_scan_request.txt`, `agri_advisory.json`, and `water_resource_brief.json` [ADDED 2.1]
- [ ] Confirm the Streamlit dashboard launches (`streamlit run visualize.py`) and Panel 0 (GEO recommendation) renders before Panel 1 — **[UPDATED 2.2] `visualize.py` now has Panel -0.9 (sector tracks) and the urbanization/land-use what-if sliders, verified headlessly via Streamlit's `AppTest` framework (zero exceptions across a full script run plus a slider+button interaction). Headless AppTest showed one intermittent native segfault in ~1/3 repeated runs in this sandbox, most consistent with matplotlib/Agg flakiness under rapid re-instantiation. Mitigated (the redundant `matplotlib.use("Agg")` call on every rerun is now guarded to only fire when needed) but not proven fixed — still confirm one real `streamlit run` before presenting; "probably fine" is not the same as watching it actually render.**
- [ ] Re-run `run_wayanad_2024_landslide_case()` and visually confirm the Red checkpoint's mean OPS exceeds the Orange checkpoint's — this is the regression test for the priority-floor bug caught during integration; if you add or modify any `PRIORITY_ZONES` entry, re-check this
- [ ] [ADDED 2.2] Run the pipeline twice in a row against the same `--twin-state-path` and confirm `drought_index`'s mean shifts between run 1 and run 2 if you manually perturb the synthetic rainfall seed — confirms `data_assimilation.py`'s blending is actually wired in, not just present as an unused file (`project_status.py::sector_da_blending_active` is the faster machine-checked way to confirm the same thing)

**Reading — every team member, not just one:**
- [ ] Read the Mamgain et al. (2024) grand ensemble paper — cite it live if asked about NEPS + GEFS combination
- [ ] Read the Sattar et al. (*Science*, 2025) Sikkim GLOF paper — you must know the permafrost landslide mechanism before presenting the Sikkim framing
- [ ] Read the README §10 Known Weaknesses section in full — every team member should be able to state each weakness without checking notes
- [ ] [ADDED 2.1] Read NRSC/MNCFC's NADAMS methodology documentation — you must be able to say precisely what it adds over the drought index actually implemented (NDVI/NDWI/SASI, soil moisture) if asked
- [ ] Assign team roles (see schedule_30h.md)

---

## 9. Sources

- Mamgain et al. (2020), "Verification of high resolution (12 km) Global Ensemble Prediction System," *Meteorol. Appl.*, NCMRWF. (NEPS-G architecture, ETKF perturbations, 23-member configuration.)
- Mamgain, Sarkar, Dube, Abhijith, George & Prasad (2024), "Grand ensemble forecasts verification based on two high resolution (~12 km) global ensemble prediction systems," *Atmospheric Research* 309:107585. (Grand ensemble combining NEPS + IMD GEFS, monsoon season verification. Verified against ScienceDirect, ADS, and the lead author's ResearchGate profile — this entry previously misattributed the finding to a fabricated "Choudhary & Srivastava (2024)"; see §10 for the correction story.)
- Wang et al. (2020), "Agile Earth observation satellite scheduling over 20 years: formulations, methods and future directions," arXiv:2003.06169. (Agile EO scheduling literature, coverage constraint formulations.)
- Sattar et al. (2025), "The 2023 Sikkim flash floods: drivers, causes and impacts of a multihazard cascade," *Science*. (Permafrost landslide mechanism, 14.7 million m³ figure, lake area timeline.)
- NCMRWF Reanalysis Data Services, `rds.ncmrwf.gov.in`. (IMDAA reanalysis access, format documentation.)
- Gelaro et al. (2010), "The THORPEX observation impact intercomparison experiment," *Mon. Wea. Rev.* 138. (THORPEX methodology — read this before the finale.)
- ECMWF TIGGE archive documentation, `ecmwf.int/en/forecasts/dataset/thorpex-interactive-grand-global-ensemble`. (NEPS-G data access via TIGGE.)
- eoPortal Directory, "RISAT-1 (EOS-4)," "Cartosat-3," and "NISAR" entries. (Swath widths, off-nadir angles, NORAD IDs.)
- NDMA Annual Reports 2018–2023 (Indian extreme events database for weight calibration).
- ICIMOD HiMAP Glacial Lake Inventory, `rds.icimod.org/metadataId=9361`. (~190 PDGLs across the Hindu Kush Himalaya — w7 source.)
- CWC "Dams in India" registry, `cwc.gov.in/major-dams`; NDMA dam registry. (Major dam locations and storage capacity — w8 source.)
- IMD operational documentation on INSAT-3DR/3DS rapid-scan mode (sector size, cadence, simultaneous sector limits) — see §3a for the specific values used; exact internal parameters are not fully publicly released.

---

## 10. Known weaknesses — read before presenting

Do not hide these from judges. Acknowledging limitations proactively is more credible
than having a judge discover them under questioning, and several of these were caught
and fixed mid-integration precisely because the original versions of this codebase
didn't say them out loud.

**w1 through w9 have not been calibrated against real events — all nine currently run on reasoned or provisional defaults.** w1–w6 have an implemented, tested (against synthetic data) calibration procedure that has not yet been run against a real archive (see `project_status.py`). w7/w8 are literature-informed defaults with no fitting procedure at all. w9=0.07 is provisional — the direction is correct (where AI and physics disagree, observation is urgent) but the magnitude has not been validated against held-out events. What to say: "The calibration code path for w1 through w6 is implemented and tested; it hasn't been run against the real 12-event archive yet, so all nine weights currently run on reasoned or provisional defaults. w7, w8, and w9 additionally have no fitting procedure at all — those three are always literature-informed or provisional, by design."

**What-if simulation is a static shock, not a dynamical rerun — and its coefficients are
uncalibrated, not just "bounded."** `what_if_simulator.py` perturbs the twin's already-computed
state and recomputes OPS through the real `OPSCalculator.compute()`. It does not re-run
NEPS-G/GEFS forward in time under the perturbed conditions. Separately, and more importantly:
every propagation coefficient (how much rainfall% or temperature-delta scales uncertainty,
spread, glacial risk, or landslide susceptibility) is a guessed number, not a fitted or cited
one. An earlier draft of this module cited Choudhary & Srivastava (2024) as support for a
specific numeric rate; that paper's actually-documented finding (see this README's own "Grand
ensemble research" section) is that extreme monsoon cells show ~3-6x climatological spread —
a magnitude observation, not a rate-per-percent. Citing it for a rate it doesn't report was a
real mistake, caught in review and fixed. **A second, deeper mistake was found later**: the
citation itself was fabricated — "Choudhary & Srivastava (2024)" is not a real publication.
The actual source is Mamgain, Sarkar, Dube, Abhijith, George & Prasad (2024), "Grand ensemble
forecasts verification based on two high resolution (~12 km) global ensemble prediction
systems," *Atmospheric Research* 309:107585 — verified against ScienceDirect, ADS, and the
lead author's ResearchGate profile. The first review checked whether the citation supported
the claim; it did not check whether the citation existed, which is the question that should
have come first and would have caught this in one pass instead of two. Both mistakes are left
visible here rather than silently scrubbed, on purpose: the simulator now reports every
scenario as a LOW/MID/HIGH range (see `_Coefficient` in `what_if_simulator.py`) instead of a
single point estimate, and both the CLI and dashboard display all three, not just MID. What to
say if
asked "why 0.12 and not 0.08": *"That coefficient isn't defensible as a point value — that's
exactly why we show a range instead of a number. The direction is literature-motivated, the
magnitude isn't, and we say so in the output itself rather than requiring the audience to trust
a number we can't back up."*

**A repeated bug pattern was found across four call sites, not fixed as isolated instances.**
`OPSCalculator.compute()` accepts `None` for seven optional fields and silently zeros that
field's contribution — correct behavior for unit tests probing partial input, wrong behavior
for a call site that means to compute the real, full-fidelity score. Across three revisions of
this package, that permissiveness let real fields go missing at `validate.py` (twice — one
instance sat inside a code comment that itself claimed to be "the bug fix") and at
`what_if_simulator.py` (once), each undetected by manual review. Rather than patch each
instance, `ops_calculator.py` now defines `OPS_PRODUCTION_FIELDS` and a `compute(strict=True)`
mode that raises immediately if any required field is `None`; every production call site
(`run_pipeline.py`, `visualize.py`, `validate.py`, `what_if_simulator.py`) now passes
`strict=True`, and `demo_synthetic.py` statically AST-checks that this remains true. What to
say if asked: *"We found the same bug shape four times across three revisions before we fixed
the mechanism instead of the instances. That's a real process failure we're naming, not hiding
— the fix is a guardrail that fails loudly in CI now, not a promise to be more careful."*

**The AI nowcaster (GraphCast) has two modes: `mode="real"` and `mode="demo"`.** `nowcast_model.py` wraps GraphCast inference. `PrecipNowcaster(mode="real")` fetches DeepMind's operational GraphCast forecast via Open-Meteo's free API (`models=gfs_graphcast025`) — no self-hosted checkpoint, no JAX, no GPU required, since Open-Meteo serves the model's real output directly. `mode="demo"` generates a synthetic precipitation field for CI/offline development. What to say: "The nowcaster runs real GraphCast inference via Open-Meteo's free API rather than self-hosting the model — self-hosting needs JAX, a ~1GB checkpoint, and an ERA5/IMDAA input-preparation pipeline that isn't hackathon-feasible in the time available. This build environment's own network can't reach the live endpoint to verify it end-to-end, so we've verified the integration against a mocked response matching Open-Meteo's documented format and will run one real smoke test before presenting. If the live fetch ever fails during the finale, the pipeline fails loudly and falls back to demo mode explicitly rather than silently presenting synthetic data as real."

**GraphCast is not an Indian national model.** It is trained on ERA5 (ECMWF). Every other component uses Indian national data (NEPS-G, GEFS, MOSDAC, IMD, CWC, GSI, ICIMOD, NDMA). If asked: "We use GraphCast for nowcasting because no Indian national equivalent with open weights exists. Every other component uses Indian national data exclusively. We consume it via Open-Meteo's serving layer, not by training or hosting it ourselves."

**The infrastructure risk layer's upstream mask is a geometric approximation, not a
basin-shapefile mask.** `load_infrastructure_risk_layer()` treats "north of the dam" as
"upstream," which is only valid for the broadly south-flowing Himalayan river systems
this hackathon focuses on — it would be wrong for, say, a north-flowing tributary or a
river that bends. What to say: "the production path is CWC basin shapefiles for an
accurate upstream mask; the hackathon fallback is a documented geometric approximation,
not a hidden one."

**Priority zone floors require careful calibration against the signals they sit on top
of.** A floor set too high silently erases the differentiation a weighted term like w5
(IMD warning tier) exists to provide — this happened during integration with the
Wayanad/Western Ghats zone (floor was 0.40, which exceeded even an active Red-alert
computed value of ~0.40, clipping Red and Orange to the identical score) and was caught
by a regression test, not by inspection. The four current floor values were checked
against this failure mode; any new zone added later needs the same check. See
`ops_calculator.py::PRIORITY_ZONES` inline comments and
`demo_synthetic.py::test_wayanad_replay_red_exceeds_orange()`.

**GEO sector parameters (5°×5°, 3 simultaneous, 4.5 min cadence) are from published IMD
documentation, not IMD's internal scheduling interface.** Exact operational constraints
may differ. What to say: "these are the publicly documented parameters; real operational
integration would require IMD's internal interface specification, which we don't have
access to."

**GraphCast is used for inference only — not trained, not fine-tuned.** NEPS-G + GEFS remains the uncertainty backbone. GraphCast contributes a complementary AI perspective on the next 6h precipitation. If asked why there is no novel ML training: "The uncertainty signal already exists operationally at NCMRWF. GraphCast provides an AI nowcast without training overhead. Our contribution is the w9 disagreement term and the nine-term OPS formula, not deriving a new ensemble from scratch."

**No real-time ISRO/IMD integration.** Both outputs (GEO rapid-scan request, LEO tasking
list) are formatted text/JSON for human review, not API calls into NRSC's tasking pipeline
or IMD's scan-scheduling interface. Full integration requires an MOU-level agreement and
access to internal systems neither of which exist for a hackathon team. What to say: "the
output format matches the information content a scheduler needs; the integration layer
itself is out of scope and would be the first conversation in any pilot."

**Validation is real for some events, synthetic for others, and explicitly labeled either
way.** The HP floods 2023 retrospective and Wayanad 2024 case study both run on synthetic
or neutral-baseline inputs by default (`use_synthetic=True`), with `CRITICAL_CAVEAT` /
explicit framing fields in the returned results dict precisely so this can't be silently
presented as real. If real NEPS-G/GEFS archive data is obtained before the finale (see
the pre-hackathon checklist), re-run `ValidationFramework(use_synthetic=False)` and the
caveat fields disappear from the output — that absence is itself the signal that real
data was used. Never manually strip the caveat field; let the code's own state determine
whether it's present.

**Land mask requires a HARD dependency** (`global-land-mask`) that needs network
access to install. This used to be a silent fallback: if the package was missing, the
code would quietly substitute a known-bad rectangular approximation that overstates
land area (especially over the Arabian Sea and Bay of Bengal) with nothing but a
printed warning to notice. As of this version, that's no longer the default —
`make_land_mask_real()` raises `RuntimeError` if the package is missing, with an
explicit `ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK=1` environment variable required to
consciously opt into the degraded approximation instead (see that function's
docstring in `data_pipeline.py` for the full reasoning). Confirm
`pip install global-land-mask --break-system-packages` succeeds during pre-hackathon
setup — `demo_synthetic.py`'s three land-mask tests
(`test_missing_land_mask_package_raises_without_override`,
`test_missing_land_mask_package_degrades_with_explicit_override`,
`test_land_mask_package_installed_gives_correct_fraction`) verify all three states
directly rather than trusting this paragraph to stay accurate.

**[ADDED 2.1] The four new sector tracks (seasonal outlook, ocean state, drought, reservoir)
are synthetic proxies, not validated products, and two of them stand in for named real
systems that are meaningfully more sophisticated than what's implemented.** Specifically:
(1) the drought index is a rainfall-deficit-only proxy — it is explicitly NOT NRSC/MNCFC's
NADAMS, which additionally uses NDVI/NDWI/SASI vegetation-stress indices from
Resourcesat-2A/AWiFS and a soil-moisture water-balance term; (2) the seasonal outlook,
ocean state, and reservoir storage fetchers all follow the documented cache-or-synthetic
pattern (`sector_data_pipeline.py`) because none of IMD's LRF, INCOIS-GODAS, OSCAT-3, or
CWC's reservoir bulletin has a documented public JSON API reachable from this build
environment — same situation `fetch_cwc_stage()` was already in for river-stage data.
None of the four are calibrated, and the drought index's blend weights (80/20
rainfall-deficit/seasonal-outlook, plus the Arabian Sea ocean modifier — see Fix 3 below)
are engineering choices, not fitted or cited weightings — same disclosure standard as every
`_Coefficient` in `what_if_simulator.py`. What to say if asked: *"These four tracks close a
real coverage gap — ocean, drought, and two sector applications the PS names explicitly —
but they're first-pass proxies. The production path for each is documented in
`sector_data_pipeline.py`'s module docstring: real NADAMS-equivalent drought assessment
needs AWiFS raster processing we haven't built; the other three need a scrape-and-cache
step because none of the source agencies expose a public API."*
**[UPDATED 2.2]** `visualize.py` now has Panel -0.9 covering all four tracks and both new
outputs, and Panel -0.8 has the urbanization/land-use sliders — verified via Streamlit's
`AppTest` framework (see §4 Layer 5), not just written and assumed to work.

**[ADDED 2.2] A real bug, not a coverage gap, was found and fixed during the 2.1→2.2 pass:**
`seasonal_outlook_grid()` and `region_for_cell()` used two independently-implemented,
disagreeing rules for which IMD homogeneous region a grid cell belongs to (Northwest India
and Central India's bounding boxes genuinely overlap — confirmed, not assumed — by 2°
latitude × 6° longitude). For any cell in that overlap strip, the drought-index VALUE was
correctly blended using one region's seasonal probability while `agri_advisory.py`'s brief
LABELED that same zone with a different region — a silent mismatch between a number and
its own stated justification. Found by testing an actual overlap-zone cell, not by
re-reading the code; fixed by making `seasonal_outlook_grid()` delegate to
`region_for_cell()` as the single source of truth, with a regression test asserting
agreement on the confirmed overlap cell specifically.

**[ADDED 2.2] Ocean-state consumption and the audit-tooling blind spot.** An external
review correctly found that `project_status.py` and `doc_consistency_check.py` — the
scripts that structurally prevent overclaiming — had zero awareness the three 2.1 modules
existed, and that `sst_anomaly`/`ocean_wind_stress` were fetched and persisted into
`TwinState` but read by nothing. Both are now fixed: `sst_anomaly` drives
`compute_drought_index()` via a domain-scale Arabian Sea modifier (§4 Layer 2d has the
mechanism and sign convention); `ocean_wind_stress` is still display-only (Panel -0.9) —
no coastal reservoir exists in this codebase to give it an honest computational use, and
one was deliberately not manufactured. `project_status.py` now has machine-derived fields
for all of this (`sector_ocean_state_consumed`, `sector_da_blending_active`,
`agri_advisory_nadams_disclaimer_present`, cache-file existence per stream), and
`doc_consistency_check.py` checks a second claim shape (ocean-consumption claims) against
them, the same narrow-allowlist-cross-checked-against-ground-truth design as the original
calibration check.

---

## 11. Package contents — ORBIT-MIND 2.1

```
orbit_mind_package/
  README.md                  This document.
  run_pipeline.py            End-to-end orchestrator. Single command that runs
                              the full pipeline (GEO primary + LEO secondary +
                              NDMA brief + dashboard PNG) and writes all output
                              files:
                                python run_pipeline.py [--mode synthetic|real]
                                                        [--hours-ahead 48]
                              Start here for any end-to-end run.
  data_pipeline.py           Data ingestion: NEPS-G + GEFS + MOSDAC INSAT-3DS +
                              IMD Heavy Rainfall Warnings (w5) + CWC River Stage
                              (w6) + GSI Susceptibility (amplifier) +
                              [NEW] ICIMOD glacial lake proximity (w7) +
                              [NEW] NDMA dam registry / infra risk (w8) +
                              monsoon cloud-probability field. Real
                              coastline-based land mask (global-land-mask).
  ensemble_state.py          Grand ensemble spread, climatological
                              normalisation, bootstrap uncertainty.
  ops_calculator.py          Nine-term OPS + two multiplicative amplifiers +
                              apply_priority_floors() / PRIORITY_ZONES.
                              w9 (nowcast-ensemble disagreement) wired in.
                              calibrate_weights() fits w1-w6, backfills
                              w7/w8/w9 from defaults, rescales to 9-key
                              sum-to-1. Backward-compatible: old 3-arg call
                              still works; nowcast_uncertainty=None → w9=0.
  nowcast_model.py           [NEW] AI precipitation nowcaster wrapping
                              GraphCast (Lam et al., Science 2023). Demo mode:
                              synthetic field from orographic climatology +
                              ensemble spread. Real mode: GraphCast inference
                              (requires ERA5 inputs + ~1GB weights). Output:
                              (precip_6h_mm, nowcast_uncertainty) → feeds w9.
  twin_state.py              [NEW] Persistent digital twin state object.
                              Holds OPS map, spread, obs gaps, nowcast field,
                              all hazard layers, timestamp. [ADDED] now also
                              persists t2m (temperature) and roc_map (rate
                              of change) — the latter fixes a real bug where
                              scenario recompute silently dropped the w3
                              term. Serializes to JSON + npz. Reloads
                              between runs. query() returns current hazard
                              state summary including t2m_mean_c/t2m_max_c.
                              TwinState.load() → fresh state if file missing.
  what_if_simulator.py       [ADDED — closes a named PS5 gap that had zero
                              prior coverage] Loads a saved TwinState and
                              runs a rainfall/temperature what-if scenario
                              through the real OPSCalculator.compute() path.
                              Read-only against the twin's saved state —
                              never persists a hypothetical as if observed.
                              CLI: python what_if_simulator.py --rainfall
                              --temperature --twin-state. See README §4, "Layer 4b — What-if scenario simulation".
  orbital_mechanics.py       Four-satellite LEO constellation: Cartosat-3,
                              Resourcesat-2A, RISAT-1A, NISAR (NORAD 65053).
  coverage_optimizer.py      SECONDARY output. Greedy + LP optimizer with
                              apply_monsoon_routing(): SAR-first Jun-Sep.
  scan_sector_optimizer.py   [NEW, friend's version] PRIMARY output.
                              INSAT-3DR/3DS rapid-scan sector selection via
                              MILP (scipy.optimize.milp) with greedy fallback.
                              RapidScanHistory class, human-readable request
                              generator (build_human_request()), driver-
                              attributed sector justification.
  insar_module.py            PSInSAR-style deformation rate estimation.
                              fit_deformation_rate(), compute_deformation_flag(),
                              run_demo_insar_pipeline(). See module docstring
                              for real-vs-synthetic distinction.
  anticipatory_action.py     NDMA Anticipatory Action Brief generator.
                              Zero extra computation: reads from OPS
                              attribution (all nine terms including w9)
                              and tasking list already computed upstream.
                              DRIVER_LABELS includes w9_nowcast so AI
                              disagreement can surface as a brief driver.
  sector_data_pipeline.py    [ADDED 2.1 — closes named PS5 gaps: "several
                              climate models," "oceanic processes," "drought
                              evolution"] Four new data streams, deliberately
                              kept OUT of OPSCalculator (timescale mismatch —
                              see module docstring): seasonal outlook (IMD
                              LRF/MMCFS — a genuine second climate-model
                              family, distinct from the NEPS-G/GEFS medium-
                              range NWP ensemble), ocean state (INCOIS-GODAS
                              SST anomaly + OSCAT-3 wind stress — NOT
                              Oceansat-3's own SSTM, which is not currently
                              operational per MOSDAC), drought index
                              (rainfall-deficit proxy, explicitly NOT NADAMS —
                              see module docstring for the gap), reservoir
                              storage (CWC bulletin, a different CWC product
                              from the w6 gauge-station stream). Same fetch/
                              status_out/synthetic-fallback contract as
                              data_pipeline.py throughout.
  agri_advisory.py           [ADDED 2.1 — Output E] First agriculture-facing
                              output in the codebase (PS5 names "agricultural
                              planning" explicitly). Reads drought_index +
                              seasonal_outlook from the twin, ranks top-N
                              zones, explicit methodology_note distinguishing
                              this from NRSC/MNCFC's real NADAMS system.
  water_resource_brief.py    [ADDED 2.1 — Output F] First water-resource-
                              facing output (PS5 names "water resource
                              management" explicitly). Reads reservoir
                              storage vs Full Reservoir Level; flags BOTH
                              low-storage (supply-stress) and monsoon-season
                              near-full (controlled-release-review) cases
                              from the same underlying number, without
                              conflating the two opposite risks.
  data_assimilation.py       [ADDED 2.2 — PS5 names "Data Assimilation"
                              explicitly] A scoped, honestly-labeled
                              sequential blending scheme (fixed scalar gain
                              per field, NOT Optimal Interpolation/4D-Var/
                              EnKF — no spatial error covariance). Applied
                              only to drought_index and sst_anomaly, the two
                              fields where temporal persistence is physically
                              correct; every fast/event-driven field (ops_map,
                              nowcast_precip) is still a deliberate plain
                              overwrite. Fixes a real overclaim: a comment in
                              run_pipeline.py and a sentence in this README
                              both asserted the twin "accumulates knowledge
                              across runs" before this file existed, which
                              wasn't true — TwinState.load() read the prior
                              state and nothing about it was ever used again.
  demo_synthetic.py          138 tests covering every component, including:
                              priority-floor regression for all
                              four zones (Teesta, Char Dham, HP Chenab,
                              Wayanad), w9 term integration (zero when None,
                              increases OPS, attribution key, DRIVER_LABELS),
                              PrecipNowcaster (shape/range, monsoon scaling,
                              error handling), TwinState (round-trip, update,
                              query structure, error handling), and the full
                              ORBIT-MIND 2.1 sector-track suite (seasonal
                              outlook tercile validity, ocean NaN-convention
                              regression guard, drought-pocket detection,
                              reservoir low/high-storage classification,
                              what-if urbanization/land-use stacking). All
                              must pass — this number drifts as tests are
                              added; trust `python demo_synthetic.py`'s own
                              output over any number written in prose,
                              including this one.
  schedule_30h.md            30-hour finale build plan with pre-staging tasks
                              (IMD API key, CWC scrape, GSI rasterization,
                              ICIMOD download, Bhoonidhi registration).
  requirements.txt           Includes global-land-mask, requests, scipy>=1.9
                              (for scipy.optimize.milp).

Output files (produced by run_pipeline.py):
  output/geo_scan_sectors.json   PRIMARY: ranked INSAT-3DR/3DS sectors, JSON
  output/geo_scan_request.txt    PRIMARY: human-readable forecaster request
  output/tasking_list.json       SECONDARY: LEO tasking, JSON
  output/tasking_list.txt        SECONDARY: human-readable version
  output/ndma_brief.json         NDMA Anticipatory Action Brief
  output/ndma_brief.txt          Human-readable version
  output/agri_advisory.json      [ADDED 2.1] Output E — Agricultural Advisory Brief
  output/agri_advisory.txt       Human-readable version
  output/water_resource_brief.json  [ADDED 2.1] Output F — Water Resource Bulletin
  output/water_resource_brief.txt   Human-readable version
  output/ops_dashboard.png       Eight-panel static dashboard (Streamlit fallback)
                                  Panels: OPS (9-term), AI nowcast precip (w9
                                  source), IMD weight, CWC weight, glacial
                                  proximity, infra risk, GSI susceptibility,
                                  InSAR flag
  output/twin_state.json         Twin persistent state — metadata, timestamp
  output/twin_state.npz          Twin persistent state — all numpy arrays
  output/run_summary.json        Which data sources were live vs. synthetic;
                                  nowcaster summary; twin_state query; geo_scan_summary
```
