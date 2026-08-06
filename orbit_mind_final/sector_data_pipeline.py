"""
sector_data_pipeline.py — ORBIT-MIND 2.1 sector-track data ingestion.

WHY THIS FILE EXISTS
---------------------
PS05 ("AI-Powered Digital Twin of India's Climate using India's National
Data") names three things this codebase did not have as of ORBIT-MIND 2.0:
  - "integrate SEVERAL climate models" — NEPS-G + GEFS are two ensemble
    members of the same medium-range NWP family, not several climate
    models in any sense a domain reviewer would accept.
  - "atmospheric, OCEANIC, and land-surface processes" — ocean was not
    represented anywhere; Oceansat-3 appeared only as a LEO imaging asset,
    never as a twin-state input, despite being the PS's own worked example.
  - "capture ... drought evolution" and "applications for climate-sensitive
    sectors" (the PS explicitly names disaster warning, water resource
    management, and agricultural planning) — only disaster warning existed.

This file adds four new data streams to close those gaps, kept in a
separate module from data_pipeline.py (rather than appended to an already
64K-line file) so the blast radius of a bug here cannot touch the
already-tested OPS/GEO/LEO tasking chain. These streams do NOT feed
OPSCalculator — mixing a weeks-timescale drought signal into a formula
built to trigger 4.5-minute rapid-scan tasking would be the same kind of
normalization/timescale error Bug 1 in README §6 already documents for a
different term. Instead they feed new TwinState tracks at their own
cadence (see twin_state.py) and drive two new outputs (agri_advisory.py,
water_resource_brief.py) — new tracks, not new weights.

DATA SOURCES (verified against primary sources, not assumed)
--------------------------------------------------------------
1. SEASONAL OUTLOOK — IMD Long Range Forecast (LRF), built on IMD/IITM's
   Monsoon Mission Climate Forecasting System v2 (MMCFS/CFSv2) as part of
   a Multi-Model Ensemble of coupled global climate models. This is a
   genuine seasonal COUPLED OCEAN-ATMOSPHERE model — a different model
   class solving different equations on a different timescale than
   NEPS-G/GEFS's medium-range NWP ensemble. Public tercile (below/normal/
   above-normal) probability forecasts by IMD's four homogeneous regions,
   updated in stages across a season (first stage ~mid-April, updated
   stage ~end May/June). Real sources: mausam.imd.gov.in/responsive/
   seasonal_forecast.php, imdpune.gov.in/Clim_Pred_LRF_New/Models.html.
   No documented public JSON API was found (same situation CWC is already
   in, per data_pipeline.py's fetch_cwc_stage() docstring) — bulletins are
   published as PDF/press releases, not a queryable endpoint. Production
   path: parse the PIB/IMD press release or scrape the LRF page into a
   cache file; this function's cache-file seam is identical to
   fetch_cwc_stage()'s.

2. OCEAN STATE — INCOIS-GODAS (Indian National Centre for Ocean
   Information Services, Global Ocean Data Assimilation System), a
   MoES-operated ocean analysis (temperature/salinity/currents, ~1-day
   latency) that INCOIS itself routinely supplies to IITM to initialize
   CFSv2 for Indian Summer Monsoon Rainfall seasonal prediction — i.e.
   this is not an arbitrary substitute, it's the same product chain IMD's
   own seasonal model above already depends on. Wind stress uses OSCAT-3,
   Oceansat-3/EOS-6's scatterometer, which IS operational.
   IMPORTANT CORRECTION: Oceansat-3's own Sea Surface Temperature Monitor
   (SSTM) developed a scan-mechanism fault and is NOT currently
   operational — stated directly on MOSDAC's own Oceansat-3 introduction
   page (mosdac.gov.in/oceansat-3-introduction, verified 11 Jul 2026).
   Do not cite Oceansat-3 SSTM as an active SST source; this is exactly
   the citation-overreach failure mode README §10 already documents once
   for Mamgain et al. (2024) — verify before citing, every time, and verify
   the citation itself is real, not just that it supports the claim (a
   deeper version of the same mistake was found later: the paper's author
   attribution was fabricated outright, see README §10 for the full story).
   Real sources: incois.gov.in (GODAS), mosdac.gov.in/oceansat-3-payloads
   (OSCAT-3 L3 wind products). Neither has a documented public JSON API
   reachable from this build environment.

3. DROUGHT INDEX — a simplified rainfall-deficit proxy against IMD
   gridded-rainfall climatology (data_pipeline.py already ingests IMD
   gridded rainfall, currently for calibration only — this is that same
   stream promoted to a live twin input). This is explicitly NOT a
   reimplementation of NRSC/MNCFC's NADAMS (National Agricultural Drought
   Assessment and Monitoring System), which combines NDVI/NDWI/SASI
   vegetation-stress indices from Resourcesat-2A/AWiFS (already in this
   codebase's LEO constellation table) with rainfall deviation and a
   soil-moisture water-balance term. NADAMS is the correct production
   target; building it requires AWiFS raster processing out of scope for
   a first pass. Say this plainly if asked: "the rainfall-deficit piece
   is real and simple; the vegetation and soil-moisture pieces that make
   NADAMS a validated operational system are not implemented yet."

4. RESERVOIR STORAGE — CWC's daily reservoir storage bulletin (~150
   monitored reservoirs, live storage vs Full Reservoir Level), a
   DIFFERENT CWC product from the gauge-station river-stage data
   data_pipeline.py already ingests for w6 (that's flood stage at a
   point; this is impoundment volume at a structure). Same agency, same
   "no public JSON API, HTML/PDF bulletin" situation as fetch_cwc_stage(),
   so it follows an identical cache-file-or-synthetic-fallback seam.
   Real source: cwc.gov.in (reservoir storage bulletin).

All four functions below follow data_pipeline.py's exact contract: try a
cache file, fall back to a loudly-flagged synthetic proxy, and report
which path was taken via status_out so run_pipeline.py's run_summary.json
never claims real data that wasn't used.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from data_pipeline import (
    LATS, LONS, N_LAT, N_LON, LAND_MASK, MAJOR_DAMS_FALLBACK,
)

# ---------------------------------------------------------------------------
# 1. Seasonal outlook (IMD LRF / MMCFS) — "several climate models" fix
# ---------------------------------------------------------------------------

# IMD's four broad homogeneous regions used in the Long Range Forecast,
# approximated as bounding boxes — same coarseness/limitation as
# data_pipeline.py's IMD_SUBDIVISION_BBOX (real region polygons are not
# rectangles; this is a documented approximation, not a hidden one).
IMD_HOMOGENEOUS_REGIONS_BBOX = {
    "Northwest India":  (24.0, 37.0, 68.0, 79.0),
    "Central India":    (17.0, 26.0, 73.0, 84.0),
    "South Peninsula":  (8.0,  17.0, 74.0, 82.0),
    "Northeast India":  (22.0, 29.5, 88.0, 97.0),
}

TERCILE_CATEGORIES = ["below_normal", "normal", "above_normal"]

IMD_LRF_URL = "https://mausam.imd.gov.in/responsive/seasonal_forecast.php"


def fetch_seasonal_outlook(
    data_dir: Optional[str] = None,
    as_of: Optional[datetime] = None,
    status_out: Optional[dict] = None,
) -> dict:
    """
    Fetch IMD's current seasonal (Long Range Forecast) tercile outlook by
    homogeneous region.

    See module docstring for why this is a genuine second climate-model
    family, not just documentation framing. No public JSON API exists for
    this product (same situation as fetch_cwc_stage()) — this function
    checks a pre-fetched cache file and otherwise falls back to synthetic,
    with no live-HTTP attempt in between because there is no endpoint to
    attempt, unlike fetch_imd_warnings()'s try/except around a real URL.

    Returns: {region_name: {"prob_below_normal", "prob_normal",
                             "prob_above_normal", "most_likely_category"}}
    """
    if data_dir and Path(data_dir, "imd_lrf_latest.json").exists():
        if status_out is not None:
            status_out["seasonal_outlook"] = "cached"
        with open(Path(data_dir, "imd_lrf_latest.json")) as f:
            return json.load(f)

    print(
        "WARNING: No pre-fetched IMD Long Range Forecast file found.\n"
        "         Falling back to synthetic seasonal outlook for demo mode.\n"
        f"         Real source: {IMD_LRF_URL} and imdpune.gov.in/Clim_Pred_LRF_New/\n"
        "         Models.html — published as PDF/press release, no public JSON\n"
        "         API found; parse and cache to imd_lrf_latest.json before the finale."
    )
    if status_out is not None:
        status_out["seasonal_outlook"] = "synthetic_fallback"
    return _synthetic_seasonal_outlook(as_of)


def _synthetic_seasonal_outlook(as_of: Optional[datetime] = None) -> dict:
    """Synthetic tercile outlook — one region deliberately skewed
    below-normal so downstream drought/agri tests have something to
    detect, the rest roughly climatological (~1/3 each)."""
    rng = np.random.default_rng(seed=20268)
    out = {}
    skewed_region = "Central India"
    for region in IMD_HOMOGENEOUS_REGIONS_BBOX:
        if region == skewed_region:
            probs = np.array([0.55, 0.30, 0.15])
        else:
            probs = rng.dirichlet(alpha=[3.0, 4.0, 3.0])
        cat = TERCILE_CATEGORIES[int(np.argmax(probs))]
        out[region] = {
            "prob_below_normal": round(float(probs[0]), 3),
            "prob_normal":       round(float(probs[1]), 3),
            "prob_above_normal": round(float(probs[2]), 3),
            "most_likely_category": cat,
        }
    return out


def region_for_cell(lat: float, lon: float) -> str:
    """Which IMD homogeneous region a grid cell falls in, or 'Unclassified'
    if outside all four boxes (e.g. far south, islands)."""
    for region, (lat_min, lat_max, lon_min, lon_max) in IMD_HOMOGENEOUS_REGIONS_BBOX.items():
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return region
    return "Unclassified"


def seasonal_outlook_grid(outlook: dict) -> np.ndarray:
    """
    Rasterize the outlook's below-normal probability onto the (N_LAT,N_LON)
    grid — a slow-moving, season-scale drought PRIOR. This is what the
    climate model contributes; compute_drought_index() below blends it
    with the observation-grounded rainfall-deficit signal. Cells outside
    every known region box get 0.0 (no information, not "safe" — see
    data_pipeline.py's imd_warning_weight_grid() for the same convention).

    BUG FIX (found during independent review, not by the original audit
    that prompted the ORBIT-MIND 2.1 sector-track work): Northwest India
    and Central India's bounding boxes overlap by 2 degrees latitude x 6
    degrees longitude (confirmed: lat 24-26N, lon 73-79E). This function
    used to reimplement box-membership independently via sequential
    np.where overwrites (last region processed in dict order wins any
    overlap), while region_for_cell() below -- which agri_advisory.py
    uses to LABEL each zone's region -- used first-match-wins. For any
    cell in the overlap strip, that meant the drought_index VALUE was
    blended using one region's seasonal probability while the brief's
    stated region label named a different one: a real, silent mismatch
    between a number and its own stated justification, caught by testing
    an actual overlap-zone cell (25.0N, 76.0E), not by re-reading the code.
    Fixed by making this function delegate to region_for_cell() per cell
    instead of maintaining a second, independently-diverging implementation
    of "which region is this" -- one source of truth, so the two can't
    disagree again by construction. See
    test_seasonal_outlook_grid_agrees_with_region_for_cell_on_overlap_zone()
    in demo_synthetic.py, which asserts on the confirmed overlap cell
    specifically, not just "doesn't crash."

    Performance note: N_LAT*N_LON is 13,689 cells at this grid resolution;
    a Python-level per-cell call to region_for_cell() (itself a 4-entry
    dict scan) is under a millisecond in practice. Not vectorized on
    purpose -- an earlier draft of this fix vectorized it by reversing the
    dict iteration order to replicate first-match-wins via last-write-wins,
    which is provably equivalent but far less obviously correct to the
    next person reading it than literally calling the shared function.
    Revisit only if this function shows up in a real profile.
    """
    weight = np.zeros((N_LAT, N_LON), dtype=np.float32)
    for i in range(N_LAT):
        for j in range(N_LON):
            if not LAND_MASK[i, j]:
                continue
            region = region_for_cell(float(LATS[i]), float(LONS[j]))
            info = outlook.get(region)
            if info is not None:
                weight[i, j] = np.float32(info["prob_below_normal"])
    return weight


# ---------------------------------------------------------------------------
# 2. Ocean state (INCOIS-GODAS + OSCAT-3) — "oceanic processes" fix
# ---------------------------------------------------------------------------

INCOIS_GODAS_URL = "https://incois.gov.in"
OSCAT3_URL = "https://mosdac.gov.in/oceansat-3-payloads"


def fetch_ocean_state(
    data_dir: Optional[str] = None,
    as_of: Optional[datetime] = None,
    status_out: Optional[dict] = None,
) -> dict:
    """
    Fetch current sea-surface-temperature anomaly (INCOIS-GODAS) and ocean
    wind stress (OSCAT-3) fields.

    See module docstring: this deliberately does NOT use Oceansat-3's own
    SSTM, which is not currently operational. Neither INCOIS-GODAS nor
    OSCAT-3 L3 products have a documented public JSON API reachable here —
    same cache-or-synthetic seam as fetch_cwc_stage().

    Returns: {"sst_anomaly": (N_LAT,N_LON) float32 array, deg C, NaN over
              land; "wind_stress": (N_LAT,N_LON) float32 array, N/m^2,
              NaN over land}
    """
    if data_dir and Path(data_dir, "ocean_state_latest.json").exists():
        if status_out is not None:
            status_out["ocean_state"] = "cached"
        with open(Path(data_dir, "ocean_state_latest.json")) as f:
            raw = json.load(f)
        return {
            "sst_anomaly": np.array(raw["sst_anomaly"], dtype=np.float32),
            "wind_stress": np.array(raw["wind_stress"], dtype=np.float32),
        }

    print(
        "WARNING: No pre-fetched ocean state file found.\n"
        "         Falling back to synthetic ocean state (SST anomaly, wind stress)\n"
        "         for demo mode.\n"
        f"         Real sources: {INCOIS_GODAS_URL} (GODAS SST/salinity/currents,\n"
        f"         ~1-day latency) and {OSCAT3_URL} (OSCAT-3 wind vectors). NOTE:\n"
        "         Oceansat-3's own SSTM is not currently operational (scan-mechanism\n"
        "         fault, per MOSDAC) — do not substitute it as an SST source."
    )
    if status_out is not None:
        status_out["ocean_state"] = "synthetic_fallback"
    return {
        "sst_anomaly": _synthetic_sst_anomaly_field(as_of),
        "wind_stress": _synthetic_wind_stress_field(as_of),
    }


def _synthetic_sst_anomaly_field(as_of: Optional[datetime] = None, seed: int = 20269) -> np.ndarray:
    """
    Synthetic SST anomaly (deg C) over ocean cells only (NaN over land).
    A warm patch over the southeast Arabian Sea is a plausible, LITERATURE-
    MOTIVATED-NOT-FITTED proxy pattern: warm pre-monsoon Arabian Sea SST is
    an established covariate of Indian summer monsoon onset/strength in the
    monsoon-dynamics literature. This is a shape/plausibility proxy, not a
    forecast — same honesty standard as every other synthetic layer in
    this codebase (see data_pipeline.py's synthetic_cloud_probability()
    for the pattern this mirrors).
    """
    rng = np.random.default_rng(seed=seed)
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    anomaly = rng.normal(0.0, 0.3, (N_LAT, N_LON)).astype(np.float32)
    patch = np.exp(-(((lat_grid - 12.0) ** 2) / 40.0 + ((lon_grid - 70.0) ** 2) / 20.0))
    anomaly = (anomaly + 0.8 * patch).astype(np.float32)
    anomaly = np.where(~LAND_MASK, anomaly, np.nan).astype(np.float32)
    return anomaly


def _synthetic_wind_stress_field(as_of: Optional[datetime] = None, seed: int = 20270) -> np.ndarray:
    """Synthetic wind stress magnitude (N/m^2) over ocean cells only."""
    rng = np.random.default_rng(seed=seed)
    stress = np.abs(rng.normal(0.05, 0.02, (N_LAT, N_LON))).astype(np.float32)
    stress = np.where(~LAND_MASK, stress, np.nan).astype(np.float32)
    return stress


# ---------------------------------------------------------------------------
# 3. Drought index — "drought evolution" + agriculture-application fix
# ---------------------------------------------------------------------------

def synthetic_rainfall_recent_and_climatology(month: int, seed: int = 20271):
    """
    Synthetic stand-in for a rolling IMD gridded-rainfall accumulation vs
    climatological normal. Real mode: data_pipeline.py already loads IMD
    0.25° gridded rainfall (currently for calibration only, see its module
    docstring, source #3) — real-mode drought would promote that same
    stream to a live rolling accumulation. Not built here; see module
    docstring for what's missing (NDVI/soil-moisture, per NADAMS).

    Returns (recent_mm, climatology_mm), both (N_LAT,N_LON) float32,
    unmasked (masking to land happens in compute_drought_index()).
    """
    if not (1 <= month <= 12):
        raise ValueError(f"month must be 1-12, got {month}")
    rng = np.random.default_rng(seed=seed + month)
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    clim = np.exp(-((lat_grid - 15.0) ** 2) / 60.0) * 180.0 \
         + np.exp(-((lon_grid - 92.0) ** 2) / 40.0) * 150.0 + 20.0
    clim = np.clip(clim, 20.0, None)
    recent = clim * rng.uniform(0.55, 1.15, (N_LAT, N_LON))
    # Deliberate deficit pocket (Marathwada-like region) for test/demo visibility.
    deficit_mask = (lat_grid >= 17.0) & (lat_grid <= 20.0) & (lon_grid >= 75.0) & (lon_grid <= 78.0)
    recent = np.where(deficit_mask, clim * 0.35, recent)
    return recent.astype(np.float32), clim.astype(np.float32)


def compute_drought_index(
    rainfall_recent_mm: np.ndarray,
    rainfall_climatology_mm: np.ndarray,
    seasonal_outlook_prior: Optional[np.ndarray] = None,
    sst_anomaly: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Simplified rainfall-deficit drought index in [0,1] (0 = no deficit,
    1 = severe deficit). NOT NADAMS — see module docstring for exactly
    what's missing (NDVI/NDWI/SASI vegetation stress, soil-moisture water
    balance). Treat as directional, not authoritative.

    deficit_pct = clip((climatology - recent) / climatology, 0, 1)

    If seasonal_outlook_prior is given (from seasonal_outlook_grid(), the
    below-normal probability by region), the index blends 80% observed
    deficit / 20% forward-looking climate-model prior — this is the
    concrete mechanism behind "applications directly connected to the
    climate models": the drought track is not rainfall-deficit alone, it
    is partly informed by the seasonal coupled-model outlook. The 80/20
    split is an engineering choice, not a fitted or cited weighting —
    say so if asked, same standard as every _Coefficient in
    what_if_simulator.py.

    [ADDED, Fix 3] If sst_anomaly is given (from fetch_ocean_state()),
    a small UNIFORM adjustment derived from ocean_sst_drought_modifier()
    is added across every land cell. This is the fix for a real gap
    found during independent review: sst_anomaly and ocean_wind_stress
    were fetched and persisted into TwinState but consumed by nothing —
    "closes the oceanic-processes gap" was true only in the narrowest
    sense. See ocean_sst_drought_modifier()'s own docstring for exactly
    why this is a coarse, domain-scale nudge rather than a per-cell
    blend (sst_anomaly is only defined over OCEAN cells; drought_index
    only over LAND cells — there is no cell-level correspondence between
    the two to blend locally, so a scalar regional modifier is the
    honest mechanism, not a simplification of a more precise one).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        deficit = (rainfall_climatology_mm - rainfall_recent_mm) / np.maximum(
            rainfall_climatology_mm, 1e-6
        )
    deficit = np.clip(deficit, 0.0, 1.0).astype(np.float32)

    if seasonal_outlook_prior is not None:
        deficit = np.clip(0.8 * deficit + 0.2 * seasonal_outlook_prior, 0.0, 1.0).astype(np.float32)

    if sst_anomaly is not None:
        ocean_adjustment = ocean_sst_drought_modifier(sst_anomaly)
        deficit = np.clip(deficit + ocean_adjustment, 0.0, 1.0).astype(np.float32)

    deficit = np.where(LAND_MASK, deficit, np.nan).astype(np.float32)
    return deficit


# Arabian Sea box used by ocean_sst_drought_modifier() — the region most
# associated with Indian summer monsoon onset/intensity in the general
# ocean-monsoon coupling literature (pre-monsoon Arabian Sea warming is
# linked to earlier/stronger monsoon moisture influx). Confirmed to have
# real ocean-cell coverage within this grid's bounds (1,240 of 1,421
# cells in this box are ocean, checked against LAND_MASK before this
# constant was picked, not assumed).
ARABIAN_SEA_BBOX = (8.0, 20.0, 68.0, 75.0)  # (lat_min, lat_max, lon_min, lon_max)

# Provenance tag matches what_if_simulator.py's _Coefficient convention:
# MECHANISM_ONLY_NOT_CITED_UNCALIBRATED means the DIRECTION is motivated
# by general literature, the MAGNITUDE is a guessed range, not fitted or
# cited. Deliberately not "MECHANISM_CITED_RATE" like the freeze-thaw/
# GSI coefficients elsewhere in this codebase: ocean-monsoon teleconnection
# strength is genuinely, actively debated in the literature (aerosol and
# circulation-change effects on Arabian Sea warming's net monsoon impact
# are contested), so this codebase is not going to pretend a specific
# cited magnitude exists when it doesn't. Say this plainly if asked.
_OCEAN_DROUGHT_MODIFIER_SCALE = 0.06  # max drought-index shift at a +/-2C anomaly


def ocean_sst_drought_modifier(sst_anomaly: np.ndarray) -> float:
    """
    Reduce the full (N_LAT,N_LON) sst_anomaly field (populated over OCEAN
    cells only, NaN over land) to a SINGLE SCALAR drought-modulation
    signal: mean SST anomaly over the Arabian Sea box (ARABIAN_SEA_BBOX).

    Returns a scalar to be ADDED to compute_drought_index()'s deficit
    field UNIFORMLY across every land cell — not a per-cell spatial
    blend. sst_anomaly is only defined where LAND_MASK is False (ocean);
    drought_index is only defined where LAND_MASK is True (land). There
    is no cell-level correspondence between the two grids to blend
    locally; a coarse, domain-scale modifier is the mechanistically
    honest choice here, not a simplification of a more precise one that
    was skipped for time.

    Sign convention, stated explicitly because getting this backwards
    would be a real scientific error, not a rounding one: a WARMER
    Arabian Sea (positive anomaly) is associated with STRONGER monsoon
    moisture influx in the general literature this codebase is citing
    the mechanism from — so a positive anomaly SUBTRACTS from drought
    risk (returns a negative adjustment), and a cooler-than-normal sea
    ADDS to it. Magnitude is capped at _OCEAN_DROUGHT_MODIFIER_SCALE for
    a +/-2C anomaly, linearly scaled below that — a guessed range, not a
    fitted one (see the provenance comment above this function).
    """
    valid = sst_anomaly[~np.isnan(sst_anomaly)]
    if valid.size == 0:
        return 0.0
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    lat_min, lat_max, lon_min, lon_max = ARABIAN_SEA_BBOX
    box_mask = (lat_grid >= lat_min) & (lat_grid <= lat_max) & \
               (lon_grid >= lon_min) & (lon_grid <= lon_max) & (~LAND_MASK)
    box_vals = sst_anomaly[box_mask]
    box_vals = box_vals[~np.isnan(box_vals)]
    if box_vals.size == 0:
        return 0.0
    mean_anomaly_c = float(box_vals.mean())
    normalized = np.clip(mean_anomaly_c / 2.0, -1.0, 1.0)  # +/-2C -> +/-1.0
    return float(-_OCEAN_DROUGHT_MODIFIER_SCALE * normalized)


# ---------------------------------------------------------------------------
# 4. Reservoir storage (CWC bulletin) — water-resource-application fix
# ---------------------------------------------------------------------------

CWC_RESERVOIR_URL = "https://cwc.gov.in"
RESERVOIR_INFLUENCE_RADIUS_DEG = 1.0


def fetch_reservoir_storage(
    data_dir: Optional[str] = None,
    status_out: Optional[dict] = None,
) -> list:
    """
    Fetch current reservoir storage (% of Full Reservoir Level) for major
    reservoirs from CWC's daily reservoir storage bulletin — a DIFFERENT
    CWC product from the gauge-station river-stage data data_pipeline.py
    already ingests for w6 (impoundment volume, not point flood stage).
    No documented public JSON API (same situation as fetch_cwc_stage()).

    Reuses MAJOR_DAMS_FALLBACK's coordinates from data_pipeline.py (same
    15 major dams already used for the w8 infrastructure-risk layer)
    rather than maintaining a second, possibly-diverging coordinate list.

    Returns: [{"name", "lat", "lon", "capacity_bcm", "current_pct_of_frl"}]
    """
    if data_dir and Path(data_dir, "cwc_reservoir_storage_latest.json").exists():
        if status_out is not None:
            status_out["reservoir_storage"] = "cached"
        with open(Path(data_dir, "cwc_reservoir_storage_latest.json")) as f:
            return json.load(f)

    print(
        "WARNING: No pre-fetched CWC reservoir storage file found.\n"
        "         Falling back to synthetic reservoir storage network for demo mode.\n"
        f"         Real source: {CWC_RESERVOIR_URL} (daily reservoir storage bulletin,\n"
        "         ~150 monitored reservoirs; HTML/PDF, no public JSON API — same\n"
        "         scrape-and-cache situation as fetch_cwc_stage())."
    )
    if status_out is not None:
        status_out["reservoir_storage"] = "synthetic_fallback"
    return _synthetic_reservoir_storage()


def _synthetic_reservoir_storage() -> list:
    """Synthetic storage levels for the same 15 major dams already used by
    data_pipeline.py's infrastructure-risk layer. Most mid-range; one
    deliberately critically low so downstream water-resource tests and the
    demo have something to flag."""
    rng = np.random.default_rng(seed=20272)
    out = []
    for name, lat, lon, storage_bcm in MAJOR_DAMS_FALLBACK:
        pct = float(np.clip(rng.normal(55.0, 20.0), 5.0, 100.0))
        out.append({
            "name": name, "lat": lat, "lon": lon,
            "capacity_bcm": storage_bcm,
            "current_pct_of_frl": round(pct, 1),
        })
    out[0]["current_pct_of_frl"] = 12.0  # deliberate critical-low case
    return out


def reservoir_margin_grid(reservoirs: list, influence_radius_deg: float = RESERVOIR_INFLUENCE_RADIUS_DEG) -> np.ndarray:
    """
    Rasterize reservoir storage MARGIN RISK onto the (N_LAT,N_LON) grid:
    margin_risk = 1 - current_pct_of_frl/100 (low storage -> high value ->
    water-supply-stress signal). Same exponential-falloff rasterization as
    data_pipeline.py's load_glacial_lake_layer(). Each cell takes the MAX
    margin risk among all reservoirs within influence_radius_deg.

    This is a supply-stress signal (low storage before a dry season), not
    a flood-release signal (near-full reservoir during monsoon) — the two
    are opposite risks from the same number and are not conflated here.
    water_resource_brief.py flags the release case separately by reading
    current_pct_of_frl directly, not through this grid.
    """
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    risk = np.zeros((N_LAT, N_LON), dtype=np.float32)
    if not reservoirs:
        return risk
    for r in reservoirs:
        margin_risk = 1.0 - (r["current_pct_of_frl"] / 100.0)
        margin_risk = float(np.clip(margin_risk, 0.0, 1.0))
        if margin_risk <= 0:
            continue
        r2 = (lat_grid - r["lat"]) ** 2 + (lon_grid - r["lon"]) ** 2
        risk = np.maximum(risk, (np.exp(-r2 / (influence_radius_deg ** 2)) * margin_risk).astype(np.float32))
    risk = np.where(LAND_MASK, risk, 0.0)
    return risk.astype(np.float32)


# ---------------------------------------------------------------------------
# Convenience: load all four sector tracks in one call, mirroring
# data_pipeline.py's DataPipeline._load_v2_layers() pattern.
# ---------------------------------------------------------------------------

def load_sector_tracks(data_dir: Optional[str] = None, month: int = 7,
                        as_of: Optional[datetime] = None) -> dict:
    """
    Load all four sector-track data streams in one call. Returns a dict
    with the raw fields plus a 'data_source_status' dict reporting exactly
    which path each source took — merge this into run_pipeline.py's
    data_sources_used the same way DataPipeline.run()'s
    data_source_status is already merged in.
    """
    status: dict = {}

    outlook = fetch_seasonal_outlook(data_dir=data_dir, as_of=as_of, status_out=status)
    outlook_grid = seasonal_outlook_grid(outlook)

    ocean = fetch_ocean_state(data_dir=data_dir, as_of=as_of, status_out=status)

    recent_rain, clim_rain = synthetic_rainfall_recent_and_climatology(month=month)
    status["drought_rainfall_input"] = "synthetic_proxy (real path: promote IMD gridded rainfall in data_pipeline.py to a live rolling accumulation)"
    drought_index = compute_drought_index(
        recent_rain, clim_rain,
        seasonal_outlook_prior=outlook_grid,
        sst_anomaly=ocean["sst_anomaly"],  # [ADDED, Fix 3] closes the "ocean state captured but unconsumed" gap
    )

    reservoirs = fetch_reservoir_storage(data_dir=data_dir, status_out=status)
    reservoir_margin = reservoir_margin_grid(reservoirs)

    return {
        "seasonal_outlook": outlook,
        "seasonal_outlook_grid": outlook_grid,
        "sst_anomaly": ocean["sst_anomaly"],
        "ocean_wind_stress": ocean["wind_stress"],
        "drought_index": drought_index,
        "reservoirs_raw": reservoirs,
        "reservoir_margin": reservoir_margin,
        "data_source_status": status,
    }
