# ORBIT-MIND — 30-Hour Finale Build Schedule

> This schedule is calibrated for BAH's actual 30-hour finale window.
> It is not aspirational. Every hour block has a hard deliverable and
> a fallback if the deliverable slips. Read the fallbacks — you will
> need at least one of them.
>
> The schedule assumes a 3-person team. Assign roles before arrival.
> Do not reassign roles during the finale: context-switching costs
> more than any single person's contribution.

---

## Team roles

| Person | Role | Owns |
|---|---|---|
| A | Data + Backend | data_pipeline.py, ensemble_state.py, ops_calculator.py, calibrate_weights |
| B | GEO (primary) + LEO (secondary) Optimizer | scan_sector_optimizer.py FIRST, then orbital_mechanics.py + coverage_optimizer.py |
| C | Dashboard + Validation | visualize.py, validate.py, anticipatory_action.py, presentation |

**Person B's task order matters.** `scan_sector_optimizer.py` is the system's PRIMARY
output and does not need Skyfield, TLEs, or any orbital mechanics — it only needs the
OPS map and a 5°x5° sector grid. Build and test it FIRST, fully working, before touching
orbital_mechanics.py. The LEO constellation is the secondary output; if time runs short
later in the day, it is the correct thing to cut back on, not the GEO optimizer.

Person A is also the integration owner — they resolve merge conflicts
and keep the shared state dict interface consistent across modules.

**[UPDATED 2.2]** `sector_data_pipeline.py`, `agri_advisory.py`, `water_resource_brief.py`,
and `visualize.py`'s Panel -0.9 + urbanization/land-use sliders are already built and
covered by `demo_synthetic.py` / Streamlit `AppTest` pre-finale — none of this is a new
Day 1 build task. `sst_anomaly` also now drives `compute_drought_index()` (Fix 3), so
"ocean state" is a real input, not just a display. What's still genuinely open, best
owned by Person C: scraping the four real data sources into the cache files these modules
already check for (`imd_lrf_latest.json`, `ocean_state_latest.json`,
`cwc_reservoir_storage_latest.json` — see pre-finale checklist below). If time is short,
that's the correct thing to cut — synthetic-fallback is honestly reported either way, and
the CLI path (`run_pipeline.py`, `what_if_simulator.py`) plus the now-updated dashboard
both already demonstrate all six outputs.

---

## Pre-finale checklist (complete BEFORE Day 0)

These are not Day 1 tasks. If any of these are incomplete at the start
of the finale, the schedule breaks immediately.

**Weather / validation data**
- [ ] NEPS-G + GEFS July–August 2023 downloaded for HP floods validation.
- [ ] Recent 10-day NEPS-G + GEFS window downloaded for live demo.
- [ ] IMDAA climatological spread precomputed (`precompute_imdaa_clim_spread()`).
- [ ] MOSDAC INSAT-3DS OLR downloaded for the demo period.
- [ ] **Open-Meteo GraphCast live smoke test**: from a machine with real internet
      access (not this build sandbox — its egress does not reach
      api.open-meteo.com), run `PrecipNowcaster(mode="real").forecast(...)` once
      and confirm it returns `fetch_status: "live"` in `summary()`, not an
      exception. This has only been verified against a mocked response so far
      (see `demo_synthetic.py`) — do this before assuming real mode works at
      the finale. If it fails, know the fallback: run_pipeline.py already
      catches this and falls back to demo mode with an honest flag, but you
      should know *why* before a judge asks.
- [ ] Total: ~15–30 GB. Confirm disk space before finale.

**ORBIT-MIND 2.0 data pre-staging (new)**
- [ ] **IMD API key registered**: go to api.imd.gov.in, request API key, confirm
      GET /public/subdivisionwise_warning returns JSON. Save a sample response as
      `data/imd_warnings_latest.json` so the cached path is exercised, not just
      the synthetic fallback.
- [ ] **CWC station snapshot scraped**: load cwc.gov.in/flood-forecasting, scrape
      current station levels, save as `data/cwc_stations_latest.json` matching the
      per-station schema (see `fetch_cwc_stage()` docstring). 15-30 min task.
- [ ] **GSI susceptibility raster rasterized**: download the GSI NLSZM (2023)
      shapefile from bhukosh.gsi.gov.in. Rasterize to the 0.25° grid and save as
      `data/gsi_susceptibility.npy`. One-time task; see `load_gsi_susceptibility()`.
- [ ] **Bhoonidhi account registered**: go to bhoonidhi.nrsc.gov.in, complete
      registration, confirm NISAR L-band SLC browse products are accessible.
      Note: actual InSAR processing (SNAPHU/ISCE2) is NOT required for the finale
      demo — `insar_module.run_demo_insar_pipeline()` runs on synthetic data. But
      you need to be able to say "we have portal access for real data post-hackathon."

**ORBIT-MIND 2.1 sector-track data pre-staging (new) — see `sector_data_pipeline.py` module docstring**
- [ ] **IMD LRF scraped**: identify the current-season bulletin at
      mausam.imd.gov.in/responsive/seasonal_forecast.php, parse tercile probabilities
      by the four homogeneous regions, save as `data/imd_lrf_latest.json` matching
      the schema `fetch_seasonal_outlook()` expects. 20-30 min task, same shape as
      the CWC scrape above.
- [ ] **Ocean state scraped**: INCOIS-GODAS SST anomaly + OSCAT-3 wind stress,
      save as `data/ocean_state_latest.json`. Do NOT substitute Oceansat-3's own
      SSTM as an SST source — confirm it's still non-operational at
      mosdac.gov.in/oceansat-3-introduction before the finale in case that's
      changed since this was written.
- [ ] **CWC reservoir bulletin scraped**: cwc.gov.in daily reservoir storage
      bulletin, save as `data/cwc_reservoir_storage_latest.json`. Different page
      from the river-stage scrape already on this checklist.
- [ ] **NADAMS methodology read**: at least one team member should be able to
      state precisely what NADAMS adds over the drought index actually built
      (NDVI/NDWI/SASI from AWiFS, soil moisture) if a judge asks the difference.

**Weights and verification**
- [ ] **Weights calibrated**: `calibrated_weights.json` produced by
      `calibrate_weights()` on real HP/Kerala event data (w1–w4 calibrated;
      w5/w6 defaults acceptable until archived IMD/CWC T-24h records are pulled).
- [ ] **6D calibration status**: be honest about what's calibrated vs. default.
      Judges may ask. The correct answer is: "w1–w4 were calibrated against 12
      events; w5–w6 use reasoned defaults pending archival IMD/CWC data retrieval."

**Code verification**
- [ ] **`demo_synthetic.py` passes all tests (116 as of this writing — trust the
      tool's own count, not this number)**: clean exit, zero failures.
      If any fail, DO NOT present that demo. Debug first.
- [ ] **`run_pipeline.py` produces output files**: run it, confirm `output/`
      contains all 13 files (see `run_summary.json`'s own `outputs` list),
      including the PNG dashboard and, [ADDED 2.1], `agri_advisory.json` and
      `water_resource_brief.json`.
- [ ] **`run_summary.json` shows correct data-source status**: no field should
      read "synthetic_fallback" if you've done the pre-staging tasks above.
- [ ] **TLEs confirmed live**: four NORAD IDs — 44804 (Cartosat-3), 41877
      (Resourcesat-2A), 51656 (EOS-4/RISAT-1A), 65053 (NISAR). Print the TLE
      epoch for each; must be within 3 days of finale date. (44857 and 51053
      were wrong in an earlier version of this file and orbital_mechanics.py —
      they pointed at RISAT-2BR1 and HYPSO-1 respectively, not our own
      satellites — fixed; verify the fix actually resolves against Celestrak
      before the finale, don't just trust this line.) EOS-6 (54415) is
      deliberately not in SATELLITES / not tasked (too coarse for disaster
      use) — don't expect a TLE fetch attempt for it.
      Confirm EOS-9/RISAT-1B (NORAD 59712, PSLV-C61 May 2025 loss) is NOT present.
- [ ] **Streamlit launches**: `streamlit run visualize.py` renders in synthetic mode,
      map loads, tasking list populates. Confirm NISAR appears in the pass list.

**Papers / background**
- [ ] Mamgain et al. (2024) — grand ensemble paper (Atmospheric Research 309:107585).
- [ ] Sattar et al. (2025, Science) — Sikkim GLOF paper.
- [ ] IMD DG's public statement on the Wayanad bulletin timeline (July 2024) — know
      the honest lead-time number (hours, not 48h) before a judge asks.

**Hardware**
- [ ] Two laptops minimum. Primary: dashboard/Streamlit. Secondary: data pipeline.
- [ ] Power strips, Ethernet cables (hackathon venue wifi is always unreliable).
- [ ] `output/ops_dashboard.png` pre-generated and ready as a static fallback if
      Streamlit fails during the presentation.

---

## Hour-by-hour schedule

### Hours 0–2: Environment and integration check

**Person A, B, C together.**

| Time | Task | Deliverable |
|---|---|---|
| H+0:00 | Clone repo, install requirements.txt on both machines | Clean install, no import errors |
| H+0:30 | Run `demo_synthetic.py` on both machines | All 138 tests green on both (one, the land-mask test, needs network access for `global-land-mask` — confirm this passed during pre-staging, not here) |
| H+1:00 | Confirm data files accessible (check paths, not content) | File sizes correct |
| H+1:30 | Launch `streamlit run visualize.py` (synthetic mode) | Dashboard renders, map loads |
| H+2:00 | Assign tasks below, no more discussion | Everyone at keyboard |

**If demo_synthetic.py fails here**: Do not proceed. Fix the failing test
before splitting up. A broken test now means a broken integration later.

---

### Hours 2–8: Real data integration (Person A)

| Time | Task | Deliverable |
|---|---|---|
| H+2:00 | Run data_pipeline.py in `validation` mode (July 2023 data) | state dict loads, shapes correct |
| H+3:00 | Check ensemble member count (expect 44; accept >=30) | Print n_members, log it |
| H+4:00 | Run ensemble_state.py on real data | blended_spread map, no NaN over land |
| H+5:00 | Run ops_calculator.py with calibrated_weights.json | ops_map with correct bounds |
| H+6:00 | Run validate.py (HP floods 2023, real mode) | Per-event recall numbers |
| H+7:00 | Save ops_map and spread_map as .npy for dashboard use | Two files in ./cache/ |
| H+8:00 | Switch pipeline to live mode (recent week data) | Live ops_map generating |

**Fallback H+5**: If NEPS-G GRIB2 loading fails (cfgrib issue), switch to
TIGGE NetCDF format — the CDS download option provides NetCDF. Update
`load_grib2_ensemble()` to use `xr.open_dataset()` directly on NetCDF.
Person A owns this fix. Do not block persons B or C.

**Fallback H+8**: If live data is unavailable, use July 2023 validation data
as the "live" demo. Tell judges: "We demonstrate on a documented extreme-event
period." This is not a failure mode — it is a feature.

---

### Hours 2–6: GEO rapid-scan optimizer — PRIMARY output (Person B)

Build this first. It has no orbital mechanics dependency — INSAT-3DR/3DS are
geostationary, so "which sector can be observed" is a pointing decision, not
a pass-scheduling problem. You only need the OPS map and a sector grid.

| Time | Task | Deliverable |
|---|---|---|
| H+2:00 | Run `generate_candidate_sectors()` on synthetic OPS — confirm ~200-400 candidate sectors generated over India | Sector count printed |
| H+3:00 | Run `ScanSectorOptimizer.select_sectors()` with solver="milp" on synthetic OPS | Up to 3 sectors selected, no crash |
| H+3:30 | Confirm MILP respects max_sectors=3 and the 2.5° minimum separation constraint | `demo_synthetic.py` §8 MILP tests pass |
| H+4:00 | Run `select_sectors()` with solver="greedy" on the same OPS map — confirm MILP total OPS >= greedy total | Both solvers produce valid, comparable output |
| H+4:30 | Run `build_human_request()` — read the output text out loud as a team | Request text is genuinely usable by a non-technical forecaster |
| H+5:00 | Wire `ops_attribution` through so sector justifications name a real driver, not just an OPS number | Justification text mentions IMD/CWC/spread/glacial/infra by name |
| H+5:30 | Integrate with Person A's real OPS map (not just synthetic) | Real-data sector recommendation produced |
| H+6:00 | Confirm `scipy.optimize.milp` is actually available (`scipy>=1.9.0`) — if not, confirm graceful fallback to greedy with a printed warning | No silent failure if MILP is unavailable |

**Fallback H+3**: If `scipy.optimize.milp` is unavailable or raises an import
error, `milp_select_sectors()` already falls back to `greedy_select_sectors()`
automatically with a printed warning — confirm this fallback path actually
runs (don't just trust the code; call it with scipy temporarily uninstalled
in a throwaway venv if you have doubts). Greedy is not exact but it is never
catastrophically wrong, and it is what THORPEX-era systems effectively did
manually anyway.

**Fallback H+5**: If sector justification text comes out generic ("CRITICAL
priority, OPS 0.71") instead of naming a driver, check that `ops_attribution`
is actually being passed through from `OPSCalculator.compute(...,
return_attribution=True)` down to `ScanSectorOptimizer(..., ops_attribution=...)`
— this is a real bug that was caught once already during development (a
placeholder attribution schema that didn't match what `ops_calculator.py`
actually returns). The fix is already in `scan_sector_optimizer.py`'s
`build_sector_justification()`; if it regresses, re-check the dict keys match
`w1_spread` through `w8_infra`, not invented names.

---

### Hours 6–8: LEO constellation — SECONDARY output (Person B)

| Time | Task | Deliverable |
|---|---|---|
| H+6:00 | Fetch live TLEs from Celestrak for all FIVE satellites — print epoch for each. Note NISAR's NORAD ID (65053) specifically, it is the newest addition and easiest to forget | Epochs within 3 days of today |
| H+6:30 | Run compute_tracks(hours_ahead=72) — check lat/lon ranges | All tracks within ±90°, ±180° |
| H+7:00 | Run get_india_passes() — verify at least 8 passes found in 72h, including at least one NISAR pass | Pass list to stdout |
| H+7:30 | Check swath polygons: spot-check 3 passes visually on a map | Polygons over correct geography |
| H+8:00 | Integrate with real OPS map + `apply_monsoon_routing()` → run coverage_optimizer.py with cloud_cover_map set | Tasking list with monsoon SAR-first routing visibly active |

**Fallback H+6**: If Celestrak fetch fails (network issue), use the fallback
TLE strings in `_load_fallback_tle()`. IMMEDIATELY print a warning in the
dashboard: "TLEs from [date] — ground track accuracy ±20 km." Do not hide this.
The GEO output (already built and working from Hours 2-6) is entirely
unaffected by this — it has no TLE dependency, which is exactly why it was
built first.

**Fallback H+7:30**: If swath polygon computation produces obviously wrong
results (polygons over the ocean when the satellite is over land), check the
azimuth calculation bug fix (README §6, Bug #2). Specifically: confirm you are
using ground track azimuth (from consecutive subpoints) not the ECI velocity
vector. The fix is four lines — it is already in orbital_mechanics.py. Run the
swath_polygon_width test from demo_synthetic.py to confirm.

**If you are running behind schedule by H+8**: the LEO output is secondary.
A working GEO recommendation with a placeholder or partially-working LEO
panel is a complete, presentable system. A broken GEO recommendation with a
polished LEO panel is not — the primary deliverable is the one that has to work.

---

### Hours 2–8: Dashboard scaffolding (Person C)

**Panel build order is strict. Panel 0 (GEO) must work before Panel 1 (OPS heatmap),
which must work before Panels 2-3 (LEO secondary). Do not start the next panel until
the previous one renders correctly from end to end.**

| Time | Task | Deliverable |
|---|---|---|
| H+2:00 | Confirm all Streamlit/Folium imports work in real mode — no import errors | Clean import, no AttributeError |
| H+2:30 | **Panel 0 (PRIMARY): GEO rapid-scan panel** — 3 urgency badges (🔴/🟠/🟡) render, human-authority warning banner visible ABOVE the sector content | Panel 0 visible at top of page |
| H+3:30 | GEO "pre-drafted request" expander opens — text reads like something a real IMD forecaster could actually send to SAC. Read it aloud as a team. | Forecaster-grade request text |
| H+4:00 | GEO download button works — `geo_scan_request.txt` downloads on click | File downloads correctly |
| H+5:00 | **Panel 1: OPS heatmap** — Folium choropleth loads with 8-term OPS, layer switch between OPS/CI/component maps works | OPS heatmap visible |
| H+6:00 | **Panels 2-3 (SECONDARY)**: satellite track overlay (NISAR shown in darkred) + LEO tasking list table with SAR/optical badge + monsoon routing caption if month is JJAS | Secondary panels visible |
| H+7:00 | Download button for LEO tasking JSON works | File downloads correctly |
| H+8:00 | Run `validate.py` in synthetic mode, display Wayanad replay results in a sidebar expander — confirm "Red OPS > Orange OPS" is visible in the output | Recall numbers in UI, no CRITICAL_CAVEAT suppressed |

**Fallback H+5**: If Folium choropleth is too slow (>10s render for 800 cells),
switch to st.image() with a matplotlib-generated PNG heatmap. The static dashboard
PNG from `run_pipeline.py` (`output/ops_dashboard.png`) is specifically designed as
this fallback — it has all 8 panels pre-rendered and is already available if the
full pipeline has been run. Less interactive but fast, and never crashes.

**If you are running behind at H+6**: Panel 0 (GEO) and Panel 1 (OPS heatmap)
are the complete, presentable system. A placeholder "LEO output available — see
tasking_list.json" note in Panels 2-3 is acceptable. A broken Panel 0 is not.

---

### Hours 8–10: Integration checkpoint (all three together)

**Do not skip this. Integration failures discovered at H+25 cannot be fixed.**

- [ ] Person A's real ops_map + attribution dict both flow into Person B's GEO optimizer — sector justifications name a real driver (IMD/CWC/spread/glacial/infra), not just an OPS number
- [ ] Person B's GEO sector list + human request text flow into Person C's Panel 0 — read the request text aloud as a team before ticking this
- [ ] Person B's LEO tasking list flows into Person C's Panels 2-3 with monsoon routing active
- [ ] GEO panel shows ≥1 sector — if all sectors come back empty on real data, the OPS map may be too flat (check that the data pipeline is feeding all 8 terms, not silently dropping some)
- [ ] Human-authority banner is visible ABOVE the sector content, not buried below it
- [ ] `run_pipeline.py` produces all 8 output files including `geo_scan_request.txt` and `geo_scan_sectors.json`
- [ ] Wayanad replay: Red checkpoint OPS > Orange checkpoint OPS — if not, a PRIORITY_ZONES floor is swallowing the IMD-tier signal (Bug 7; see README §6); check the Western Ghats floor value
- [ ] TLE epoch warning showing correctly if using fallback TLEs — GEO panel is entirely unaffected by TLE status (no dependency), confirm this explicitly so the team doesn't accidentally treat a TLE failure as a GEO failure
- [ ] `demo_synthetic.py` all 55 pass (one land-mask skip is acceptable if global-land-mask unavailable — must have been confirmed during pre-staging)

**If integration is broken at H+10**: Fix the GEO optimizer first. It has no TLE
dependency, no orbital mechanics, no Skyfield — the most common integration failures
(TLE fetch, swath polygon) cannot affect it. If GEO is broken, the problem is in
the OPS→attribution→ScanSectorOptimizer data flow, which Person A and B own
together. Person C writes the presentation during this time.

---

### Hours 10–18: Validation and hardening (split)

**Person A: Run full HP 2023 retrospective**

| Time | Task | Deliverable |
|---|---|---|
| H+10 | Run validate.py on all 5 HP flood events in real mode | Per-event recall table |
| H+12 | If mean recall < 0.5: investigate. Check ensemble spread at T-24h for each event. | Diagnosis written down |
| H+14 | Run Sikkim observation gap analysis | Timeline document |
| H+16 | Write the honest validation narrative (see §5 in README) | 200-word paragraph for presentation |
| H+18 | Finalize calibrated_weights.json based on real-data calibration | Weights locked |

**If recall < 0.4 on real data**: This is a real result. Do not hide it.
Investigate: was ensemble spread genuinely elevated over those districts at T-24h?
If not — say so: "For X of 5 events, the ensemble was uninformative at T-24h.
This is an important finding: it tells us which event types OPS-based tasking
helps and which it does not." Honest partial results beat fabricated good ones.

**Person B: GEO verification + LEO hardening**

| Time | Task | Deliverable |
|---|---|---|
| H+10 | **GEO: stress test** — run `select_sectors()` on five different OPS maps (real, synthetic, high-IMD-warning, all-zero, uniform). Zero-OPS must return no sectors. All others must return ≤3 sectors with valid justification text | No crashes, valid output on all five |
| H+11 | **GEO: greedy vs MILP comparison** — run both solvers on the real OPS map and print total mean OPS for each. MILP total must be ≥ greedy total | Printed comparison, MILP ≥ greedy confirmed |
| H+12 | **LEO: monsoon routing** — test cloud_cover_map toggle: NISAR and RISAT-1A unblocked, optical sensors (Cartosat-3, Resourcesat-2A) blocked when cloud_probability > 0.60 | Visual check in dashboard, monsoon caption visible |
| H+14 | **LEO: compute OPS coverage gain** vs a fixed-schedule baseline (random-pass, no uncertainty routing). Express as a percentage improvement. | % improvement figure — one real number |
| H+16 | **GEO: read the human-readable request aloud as a team** one more time. Confirm every member can explain what "SAC" is, what "rapid-scan sector" means, and who the "duty forecaster" is — a judge WILL ask what happens next after the request is generated | All three can explain fluently |
| H+18 | **Prepare 2-minute demo walkthrough**: Panel 0 GEO recommendation (45s) → Panel 1 OPS heatmap (30s) → Panels 2-3 LEO tasking (30s) → NDMA brief (15s). Panel 0 gets the most time because it is the primary output | Rehearsed, timed at <2 min |

**Person C: Presentation**

Slide order is deliberate. The GEO rapid-scan insight is the system's single most
compelling differentiator — it must land by Slide 3, not as an afterthought in Slide 6.

| Time | Task | Deliverable |
|---|---|---|
| H+10 | Slide 1: Problem statement — "IMD forecasters request rapid-scan by phone. No automated loop from ensemble uncertainty to scan scheduling exists today." (one sentence per bullet, no jargon) | Draft |
| H+11 | Slide 2: Why this gap exists — THORPEX targeted dropsondes over oceans for NWP; INSAT-3DR is GEO and can respond in 4.5 min; these are categorically different problems | Draft |
| H+12 | Slide 3: **ORBIT-MIND primary output** — show the actual `geo_scan_request.txt` text (or a screenshot of it). A pre-drafted forecaster request is the most operational thing in the system. Judges should see it on slide 3, not described — shown. | Draft |
| H+13 | Slide 4: How the OPS is computed — 8-term formula (one line each), two amplifiers, priority zone floors. Two example cells: a monsoon-uncertain Himalayan cell and a quiet peninsular cell. Show the numbers. | Draft |
| H+14 | Slide 5: LEO secondary output — Cartosat-3, RISAT-1A, NISAR tasking list. One actual assignment with UTC window, swath mode, and driver attribution. Make explicit it is SECONDARY. | Draft |
| H+15 | Slide 6: Validation — HP 2023 recall table (real or synthetic, explicitly labelled either way) + lead-time sensitivity. If real numbers are available, use them. If synthetic, say so. | Draft |
| H+16 | Slide 7: Wayanad 2024 — observation gap framing ONLY. "Had ORBIT-MIND been running, NISAR would have been tasked to the Mundakkai slopes on July 28 based on Red Alert + Very High GSI susceptibility. Pre-disaster SAR imagery would have been available." Do NOT claim prediction of the landslide. | Draft |
| H+17 | Slide 8: What ISRO/IMD gets — three bullet points, operational language: (1) GEO scan decisions automated from ensemble uncertainty, (2) LEO tasking prioritized by life-safety value, (3) NDMA anticipatory action brief as second user from the same computation | Draft |
| H+18 | Full deck review with team — read every bullet aloud, any claim that can't be defended gets removed | Deck locked |

**Slide 3 hard rule**: Show the actual `geo_scan_request.txt` output, not a
diagram of it. Judges are ISRO/IMD scientists. They will immediately recognize
the format of a SAC rapid-scan request. Seeing the real text output will land
harder than any diagram. If the text is too long for a slide, show the sector
header + the first CRITICAL sector block + the human-authority line.

**Slide 7 hard rule**: The word "predict" must not appear in the Sikkim or
Wayanad slide. The word "monitor" replaces it. If anyone on the team says
"we would have predicted the GLOF/landslide," correct them immediately. The
honest claim is: "We would have been observing the region. NISAR imagery on
July 28 would have been available to NDMA 36 hours before the event. What
they chose to do with it is a human decision we don't claim to have made."

---

### Hours 18–24: Demo rehearsal and hardening

| Time | Owner | Task |
|---|---|---|
| H+18 | All | Full dry run: live dashboard demo, 8 minutes, no notes — must start with Panel 0 (GEO recommendation), not Panel 1 (OPS heatmap). Panel 0 is the primary output and gets the first 45 seconds. |
| H+19 | C | Incorporate feedback from dry run into deck |
| H+20 | A+B | Fix any bugs surfaced in dry run — GEO bugs first, LEO bugs second |
| H+21 | All | Q&A practice: each person asks two hostile questions from README §7. The "IMD already does rapid scans manually" question MUST be practiced by every member — it is the most likely question in the room and has the most precise required answer. |
| H+22 | C | Final dashboard check: human-authority banner above Panel 0, data mode label (synthetic/real) visible, "decision support only" in footer |
| H+23 | A | Final data pipeline run — confirm live OPS map current, all 8 output files produced |
| H+24 | B | Fetch fresh TLEs — confirm epochs still valid (LEO); confirm `scipy.optimize.milp` still importable (GEO) — two separate checks |

**Q&A practice is mandatory.** The judge questions in README §7 are the
actual questions ISRO scientists ask. Each team member must be able to
answer each question without looking at notes. Rotate who answers. The
following two questions are the most likely for THIS specific system and
must be drilled until the answer comes out cleanly under pressure:
  "IMD already does rapid scans manually — what are you actually adding?"
  "Isn't this just THORPEX applied to India?"
The answers are in README §7. Practise the exact phrasing, not a paraphrase.

---

### Hours 24–28: Buffer and polish

This is buffer time, not scheduled work time. It becomes scheduled work
time the moment something breaks or takes longer than planned — which it will.

Reserved for:
- Any data pipeline issue that surfaced in the dry run
- Dashboard performance optimization (if render is slow)
- Additional validation events if time permits
- Slide refinement

If you reach H+24 with nothing broken: use this time to run the full
validation suite one more time and sleep. Cognitive decline at H+26
is more likely to hurt you than the extra polish helps.

---

### Hours 28–30: Submission window

| Time | Task |
|---|---|
| H+28:00 | Final `demo_synthetic.py` run — must be 138/138 (one land-mask skip acceptable if confirmed during pre-staging) |
| H+28:15 | Verify all 8 output files exist in output/: geo_scan_request.txt, geo_scan_sectors.json, tasking_list.json, tasking_list.txt, ndma_brief.json, ndma_brief.txt, ops_dashboard.png, run_summary.json |
| H+28:30 | Final validation run — screenshot real recall numbers if real data was used. If synthetic, confirm CRITICAL_CAVEAT is visible in output — do not strip it. |
| H+29:00 | Submission package: zip of code + deck + README + geo_scan_request.txt example + tasking JSON example |
| H+29:30 | Backup: upload to Google Drive, email to each team member |
| H+29:45 | Hard stop. No more changes. Practice the intro sentence instead. |

**The intro sentence** (rehearse it until it is automatic):
"IMD forecasters request INSAT rapid-scan by phone. No automated loop from
ensemble uncertainty to scan scheduling exists today. ORBIT-MIND closes that
gap — and extends it to LEO satellite tasking and NDMA disaster briefs from
the same computation."

That is 34 words. Every team member should be able to say it cold, in under
15 seconds, having just woken up. It leads with the GAP (phone call) before
the SOLUTION (ORBIT-MIND), because judges respond to problems before solutions.

**The one-sentence version for when you have even less time**:
"ORBIT-MIND is the first system to automate INSAT-3DR/3DS rapid-scan sector
decisions using ensemble uncertainty, weighted by life-safety value, for
India's monsoon season."
That is 26 words. Memorise both. The longer one for presentations, the
shorter one for elevator conversations with judges between sessions.

---

## What to do when things break

**GRIB2 loading error** → Switch to TIGGE NetCDF. Person A owns this.
**Celestrak fetch fails** → Use fallback TLE strings. Add epoch warning to UI.
**Skyfield install fails** → Use synthetic orbital model. Label it clearly.
**Dashboard crashes** → Switch to static matplotlib PNG + st.image(). Slower, works.
**Calibration recall < 0.4** → Report honestly. This is a finding, not a failure.
**NCMRWF data portal down** → Use TIGGE/CDS fallback. Register on CDS before the finale.
**One team member incapacitated** → A covers data + orbital. C covers dashboard + validation.

---

## What not to do

- Do not rewrite any module from scratch during the finale.
  The code is already written. Debug, don't rebuild.
- Do not add new features after H+20.
  Polish what exists. New features introduce new bugs.
- Do not build Panel 1 (OPS heatmap) before Panel 0 (GEO recommendation) works.
  Panel 0 is the primary output. A beautiful heatmap with a broken GEO panel is
  a failed demo. Build in order: GEO → heatmap → LEO.
- Do not claim the Sikkim GLOF or the Wayanad landslide was predictable from ensemble spread.
  The correct word is "monitor," not "predict." Even once, under pressure from a
  judge who seems to want that answer.
- Do not describe the GEO sector recommendation as "commanding" the satellite.
  The system makes a recommendation. The IMD duty forecaster decides. The word
  "autonomously" must never appear in any output without the word "not" before it.
- Do not show the dashboard in synthetic mode without labeling it clearly.
  If a judge discovers the data is synthetic and you didn't say so,
  the entire submission is discredited.
- Do not cite EOS-9/RISAT-1B. It does not exist in orbit.
- Do not use arbitrary weights. calibrated_weights.json must exist and must have
  all eight keys (w1-w8). If it has only six keys, it is a legacy file — run
  calibrate_weights() to produce a complete one before the finale.
- Do not trust that "it worked on my machine" for scipy.optimize.milp.
  Run `python3 -c "from scipy.optimize import milp"` on the hackathon machine
  before anything else. If it fails (scipy < 1.9.0), the GEO optimizer will
  silently fall back to greedy — which is fine, but you should know it happened.
