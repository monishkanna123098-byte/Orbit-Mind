# Judge Q&A — read this before the finale, not during it

Every answer below is written so it can be said out loud, verbatim, without sounding
defensive. The goal is not to hide weaknesses — every judge worth impressing will find them
in five minutes of reading the code. The goal is to never be the team visibly discovering its
own limitation live, in front of the panel, for the first time. If you're asked something not
covered here, the fallback rule is: **state what's real, state what's not, don't guess a
number you can't defend.**

---

### "Is this actually predicting anything, or just showing current data?"

Short answer: both, at different confidence levels. `TwinState.query()` tells you the current
hazard state from the last pipeline run — that part is real. `nowcast_model.py` wraps
GraphCast for a 6-hour precipitation forecast; `PrecipNowcaster(mode="real")` fetches
DeepMind's actual operational GraphCast output via Open-Meteo's free API, and
`PrecipNowcaster(mode="demo")` generates a climatology-shaped synthetic field for CI/offline
use — both are stated plainly in the code and the README. **Say this directly if asked**:
"The nowcast pathway is wired end-to-end and runs real GraphCast inference via Open-Meteo
rather than self-hosting the model. We verified the integration against a mocked response
matching Open-Meteo's documented API format, since this build environment's network can't
reach the live endpoint — we'll run one real smoke test before presenting. If the live fetch
fails during the finale, it fails loudly and falls back to demo mode explicitly, it doesn't
silently pass off synthetic data as real."

### "What does 'what-if simulation' actually mean here?"

It's a bounded sensitivity analysis, not a forecast. You move two sliders — rainfall % and
temperature delta — and the tool recomputes the hazard map using the same math the live
pipeline uses, showing you which areas would become more urgent under that scenario. It does
**not** re-run the weather model forward in time under the new conditions; that would need
the full ensemble NWP stack. **Say this directly if asked**: "This answers 'given what we
know right now, how does the picture change if conditions get worse' — not 'here is what will
actually happen.' Those are different questions and we don't conflate them."

### "Why 0.12°C⁻¹ for the glacial risk coefficient — where does that number come from?"

It doesn't come from anywhere precise, and we don't claim it does. The *direction* of the
effect (warming raises glacial-lake risk) is motivated by the permafrost-thaw mechanism behind
the 2023 Sikkim GLOF (Sattar et al., *Science* 2025) — a real, cited mechanism paper. The
*magnitude* is not in that paper or any other source we have; it's an engineering placeholder.
That's why the tool reports a **LOW/MID/HIGH range**, not a single number — quote the range,
not the midpoint, if pressed further. **Say this directly if asked**: "We could have picked a
number and stated it with false confidence. We chose to show the range instead, because that's
the honest representation of what we actually know."

### "Your README mentions you cited a paper for something it doesn't say — what happened?"

Two things, found in two separate passes. First: an earlier draft cited Choudhary & Srivastava
(2024) as support for a specific rainfall-to-uncertainty scaling rate. Re-checking against
what that paper actually reports (elevated ensemble spread — roughly 3-6x climatological — in
extreme monsoon cells, not a rate per percent of rainfall change), the citation was doing more
work than the source supported. We caught it, corrected the docstring and the README, and
replaced the point estimate with the uncalibrated range described above. Second, found later
and more serious: "Choudhary & Srivastava (2024)" turned out not to be a real paper at all —
there is no such publication. The actual source for the 3-6x climatological-spread finding is
Mamgain, Sarkar, Dube, Abhijith, George & Prasad (2024), *Atmospheric Research* 309:107585,
verified against ScienceDirect, ADS, and the lead author's ResearchGate profile. The first
review asked "does this citation support the claim" and stopped there; it should have first
asked "does this citation exist." **Say this directly if asked**: "We'd rather show you both
mistakes and both fixes than have you find the mismatch yourselves — including the fact that
our own first review of this exact citation wasn't thorough enough to catch that it was
fabricated, not just misapplied." That answer is more credible than pretending either number
was always sourced correctly.

### "How were your weights (w1-w9) calibrated?"

The calibration procedure for w1 through w6 (leave-one-out grid search, see `calibrate_weights()`
in `ops_calculator.py` and the events list in the README) is implemented and tested end-to-end
against synthetic data. It has NOT yet been run against the real 12-event historical archive —
that requires manually pulling NEPS-G/GEFS spread and IMD-affected-district data per event from
TIGGE/NDMA, which hasn't been done (see `project_status.py`). Until it has, w1 through w6 run on
reasoned defaults, the same status w5/w6 always had. w7 (glacial lake) and w8
(infrastructure) use literature-informed defaults, not fitted values — there is no fitting
procedure for them at all. w9 (AI nowcast
disagreement) is provisional — the direction is right (disagreement between physics and AI
should raise priority) but the magnitude is unvalidated, because it depends on the nowcaster
actually running in real mode, which it doesn't yet. **Say this directly if asked**: "Six of nine weights have not yet been calibrated against real
events — they have an implemented, tested calibration methodology with a clear path to real
data once we collect the historical archive. The other three have no fitting procedure at all,
by design, and use reasoned or provisional defaults."

### "Is this a digital twin, or a satellite tasking tool with extra steps?"

Legitimate question, and an earlier draft of this README would have deserved the criticism.
The primary deliverable is the twin: a persistent, queryable climate hazard state
(`TwinState`), now covering both precipitation-driven hazard and temperature, with short-term
prediction and what-if simulation on top. Satellite tasking (the GEO sector optimizer and LEO
scheduler) is a downstream *application* of the twin — "given the twin's current state, where
should limited satellite attention go" — not the twin itself. We built the tasking layer first
because it was technically interesting, then had to go back and build the parts PS5 actually
asked for. **Say this directly if asked**: "You're right to ask. We reordered our own
priorities mid-build once we re-read the problem statement carefully, and the README reflects
that correction rather than hiding the original sequencing."

### "How much of this runs on real data right now, today?"

Everything you've seen in this demo runs in `mode="synthetic"`. Real-mode requires
registrations and downloads (NEPS-G, GEFS, IMDAA, MOSDAC, GSI shapefiles, CWC station scrape)
that were not completed before this demo, and satellite TLEs fall back to placeholder values
in this environment because live Celestrak fetch isn't available here. This is disclosed in
`run_pipeline.py`'s own output (`data_sources_used` dict) every time it runs — nothing is
hidden behind a synthetic/real toggle without saying which mode is active.
**Say this directly if asked**: "Today: fully synthetic, transparently labeled as such at
every output. The data pipeline, the registration list, and the fallback behavior are all
built and tested — what's missing is the several-day lead time to get external data access
approved, which we didn't have."

### "You've rebuilt parts of this three times — why should we trust it's stable now?"

We'd rather you hear this from us: yes, this went through three substantial revisions in a
short window, and each one caught real bugs in the previous one (a missing field silently
zeroing a hazard term, a citation that overstated what a paper actually said, a scope that
didn't match the problem statement). What changed in the last pass isn't just "more fixes" —
it's a guardrail (`OPSCalculator.compute(strict=True)`, enforced by a static test) that makes
the specific bug class we kept re-finding fail loudly in testing instead of silently shipping.
**Say this directly if asked**: "We're not claiming zero remaining bugs. We're claiming the
review process now catches an entire category of the bugs we were finding manually before,
which is a different and better guarantee than 'we were careful this time.'"

### "You said you 'integrate several climate models' — isn't that just two flavors of the same weather ensemble?"

That was a fair criticism through the earlier version of this package: NEPS-G and GEFS are
both medium-range NWP ensemble members, not several distinct climate models. As of this
version, the twin also ingests IMD's Long Range Forecast, built on IMD/IITM's Monsoon Mission
CFSv2 (MMCFS) — a genuinely different model class: a seasonal, coupled ocean-atmosphere climate
model, not a medium-range weather ensemble. So there are now three model families feeding the
twin: dynamical NWP (NEPS-G+GEFS), AI nowcast (GraphCast), and seasonal coupled climate model
(MMCFS via IMD LRF), each contributing at its own native timescale. **Say this directly if
asked**: "You caught something real in an earlier version. We fixed it by adding a genuine
second model class, not by relabeling what we already had."

### "PS5 names Oceansat as an example data source — where's the ocean in this twin?"

Through the previous version, nowhere — Oceansat-3 only appeared as a LEO imaging satellite
in the tasking table, never as a twin-state input, which is a fair gap to call out since PS5
uses it as its own worked example. The twin now holds an ocean-state track: sea-surface-
temperature anomaly from INCOIS-GODAS (the same ocean analysis product IITM itself uses to
initialize MMCFS above) and wind stress from OSCAT-3, Oceansat-3's scatterometer. We
deliberately did not use Oceansat-3's own onboard SST instrument — its SSTM developed a
scan-mechanism fault and MOSDAC's own page states it is not currently operational, so citing
it would have been the same kind of citation error this document already owns up to elsewhere
(Mamgain et al., above — see that entry for why we now also double-check that a citation is
real, not just that it supports the claim). SST anomaly isn't just stored, either — it drives a real
computation: a domain-scale Arabian Sea modifier nudges the drought index (warm anomaly
lowers drought risk, cool raises it), which was itself a gap an external review caught after
the first pass only fetched and persisted the data without reading it back out anywhere.
**Say this directly if asked**: "We checked before citing it, found the instrument wasn't
actually live, and used the product that's genuinely operational instead."

### "OK, but does the wind-stress field actually do anything, or is that one still just sitting there?"

Just sitting there, honestly — and we're not going to pretend otherwise. It's fetched,
persisted, and shown on the dashboard, but it doesn't drive any computation. We looked for a
legitimate use before shipping this and didn't manufacture one: none of the fifteen major
dams in this codebase's infrastructure layer are actually coastal (the closest, Koyna and
Sardar Sarovar, are 50-100km inland), so bolting wind stress onto a water-resource or
cyclone advisory would have been inventing a mechanism to fill a checkbox, which is exactly
the kind of thing this document's whole approach is built to avoid. **Say this directly if
asked**: "That one's honestly still just captured, not consumed — the real use case would be
a coastal cyclone/storm-surge track, which doesn't exist in this codebase, and we'd rather
tell you that than force a fake connection to something inland."

### "PS5 names agriculture and water resource management explicitly — I only see disaster outputs here."

Also a fair gap through the previous version — disaster warning (NDMA brief, satellite tasking)
was the only sector application built, and PS5 names three sectors, not one. Two new outputs
close that: an Agricultural Advisory Brief (driven by a rainfall-deficit drought index, itself
partly informed by the seasonal climate-model outlook) and a Water Resource Bulletin (driven by
CWC reservoir storage, flagging both low-storage supply stress and, in monsoon months, near-full
reservoirs that need a human operator reviewing a release schedule). Neither is a validated
operational product — say so directly if pushed on it. The drought index in particular is
explicitly not NRSC/MNCFC's real NADAMS system, which additionally uses AWiFS-derived
vegetation-stress indices and a soil-moisture term we haven't built. **Say this directly if
asked**: "These are first-pass, not production-grade — but the architecture is real and
extensible, and we're specific about exactly what a production version would still need,
starting with NADAMS's vegetation and soil-moisture components."

### "PS5's text literally names 'Data Assimilation' as the fusion mechanism — where is that in this twin?"

Through the previous version, nowhere — `TwinState.load()` read the prior run's state into memory and `TwinState.update()` immediately overwrote every field with the new run's values. A code comment directly above that overwrite even claimed the twin "accumulates knowledge across runs," which wasn't true — found by tracing what the code actually does with the loaded prior state (nothing), not by re-reading the comment. As of this version, two fields — `drought_index` and `sst_anomaly` — go through a real sequential blend with the twin's previous persisted value before being written back: `analysis = (1-K)*background + K*observation`, with a fixed gain per field. We are not calling this Optimal Interpolation, 4D-Var, or an Ensemble Kalman Filter — none of those describe a single hand-picked scalar gain, and we're not going to borrow their names for something simpler. Every other field (`ops_map`, `nowcast_precip`, the acute-hazard OPS inputs) is still a plain overwrite, deliberately: blending a stale prior into the numbers that drive satellite tasking would make them laggy, not more sophisticated. **Say this directly if asked**: "It's a real, working, tested first-pass data-fusion mechanism on the two fields where persistence is physically correct — not the full assimilation system the PS's phrasing might suggest, and we're not going to call it that."

---

*One rule for anything not listed above: if you don't know the number, don't invent one on
stage. "That's not calibrated yet, and here's exactly what would be needed to calibrate it" is
a stronger answer than a confident guess that falls apart under a follow-up question.*
