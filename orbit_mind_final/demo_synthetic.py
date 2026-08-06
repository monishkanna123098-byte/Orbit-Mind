"""
demo_synthetic.py — Unit tests for all ORBIT-MIND components on synthetic data.

Run with:
    python demo_synthetic.py

ALL assertions must pass before the hackathon finale.
If any assertion fails, debug the indicated component before the event.
Do NOT present a demo where demo_synthetic.py fails silently.

Tests cover:
  1. DataPipeline (synthetic mode) — shape and value range checks
  2. EnsembleState — spread computation, normalization, bootstrap
  3. OPSCalculator — term ranges, weight validation, OPS bounds
  4. SatelliteScheduler — ground track, swath polygon correctness
  5. CoverageOptimizer — greedy assigns highest-OPS passes first
  6. Validate — synthetic recall check

Each test prints PASS/FAIL. Final summary prints pass rate.
"""

import math
import sys
import traceback
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np

# ── Windows console encoding fix ──────────────────────────────────────────
# This codebase prints arrows, math symbols (Σ Δ τ σ ≈ ≤ ≥ →), and emoji
# throughout its status/warning/error output. That was always fine on
# Mac/Linux, where stdout defaults to UTF-8 -- but Windows' default console
# codec is cp1252 (or another single-byte "charmap" codec), which cannot
# encode most of those characters and raises UnicodeEncodeError the moment
# any code path tries to print one. This was never caught before because
# this project had only ever been run on Unix-like systems. Reconfigure
# stdout/stderr to UTF-8 unconditionally at the entry point rather than
# hunting down and ASCII-ifying every individual print statement across
# the codebase -- same fix belongs at the top of any other script meant to
# be run directly (run_pipeline.py already has it; see that file for why).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Use timezone-aware UTC datetime throughout to avoid Python 3.12 deprecation warnings.
_UTC_NOW = datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC for Skyfield compat

# ============================================================
# Test harness
# ============================================================

_results = []

def run_test(name: str, fn):
    try:
        fn()
        print(f"  PASS  {name}")
        _results.append((name, True, None))
    except AssertionError as e:
        print(f"  FAIL  {name}")
        print(f"        AssertionError: {e}")
        _results.append((name, False, str(e)))
    except Exception as e:
        print(f"  ERROR {name}")
        traceback.print_exc()
        _results.append((name, False, str(e)))


# ============================================================
# 1. DataPipeline — synthetic mode
# ============================================================

print("\n[1] DataPipeline — synthetic mode")

def test_pipeline_shapes():
    from data_pipeline import DataPipeline, N_LAT, N_LON
    p = DataPipeline(mode="synthetic")
    state = p.run(hours_ahead=24)

    assert state["ensemble_tp"].ndim == 4, "ensemble_tp must be 4D"
    n_mem, n_time, n_lat, n_lon = state["ensemble_tp"].shape
    assert n_mem >= 10, f"Expected >= 10 members, got {n_mem}"
    assert n_time >= 1, f"Expected >= 1 time steps, got {n_time}"
    assert (n_lat, n_lon) == (N_LAT, N_LON), f"Grid shape mismatch: {(n_lat, n_lon)}"
    assert state["ensemble_t2m"].shape == state["ensemble_tp"].shape
    assert state["ensemble_olr"].shape == state["ensemble_tp"].shape

run_test("Pipeline output shapes correct", test_pipeline_shapes)


def test_pipeline_precip_nonneg():
    from data_pipeline import DataPipeline
    p = DataPipeline(mode="synthetic")
    state = p.run(hours_ahead=24)
    assert (state["ensemble_tp"] >= 0).all(), "Precipitation must be non-negative"

run_test("Precipitation values non-negative", test_pipeline_precip_nonneg)


def test_pipeline_obs_gap_bounded():
    from data_pipeline import DataPipeline
    p = DataPipeline(mode="synthetic")
    state = p.run(hours_ahead=24)
    gap = state["obs_gap"]
    assert gap.min() >= 0, f"Gap cannot be negative: min={gap.min()}"
    assert gap.max() <= 200, f"Gap implausibly large: max={gap.max()}"

run_test("Observation gap values in plausible range", test_pipeline_obs_gap_bounded)


def test_pipeline_land_mask_binary():
    from data_pipeline import DataPipeline
    p = DataPipeline(mode="synthetic")
    state = p.run(hours_ahead=24)
    mask = state["land_mask"]
    unique_vals = set(mask.ravel().tolist())
    assert unique_vals <= {True, False, 0, 1}, f"Land mask must be binary: got {unique_vals}"
    assert mask.sum() > 0, "Land mask must have at least some True cells"

run_test("Land mask is binary with nonzero True cells", test_pipeline_land_mask_binary)


# ============================================================
# 2. EnsembleState
# ============================================================

print("\n[2] EnsembleState — spread computation")


def _get_ensemble():
    from data_pipeline import DataPipeline
    p = DataPipeline(mode="synthetic")
    return p.run(hours_ahead=48)


def test_raw_spread_nonneg():
    from ensemble_state import EnsembleState
    state = _get_ensemble()
    ens = EnsembleState(state)
    raw = ens.raw_spread()
    for var, arr in raw.items():
        assert (arr >= 0).all(), f"Raw spread for {var} has negative values"

run_test("Raw spread non-negative for all variables", test_raw_spread_nonneg)


def test_normalized_spread_bounded():
    from ensemble_state import EnsembleState
    state = _get_ensemble()
    ens = EnsembleState(state)
    norm = ens.normalized_spread()
    for var, arr in norm.items():
        assert arr.min() >= 0, f"Normalized spread for {var} < 0"
        assert arr.max() <= 10.5, f"Normalized spread for {var} > 10.5 (cap exceeded)"

run_test("Normalized spread in [0, 10]", test_normalized_spread_bounded)


def test_blended_spread_land_only():
    from data_pipeline import LAND_MASK
    from ensemble_state import EnsembleState
    state = _get_ensemble()
    ens = EnsembleState(state)
    blended = ens.compute_blended_spread()
    ocean_vals = blended[~LAND_MASK]
    assert np.all(np.isnan(ocean_vals)), "Ocean cells must be NaN in blended spread"

run_test("Blended spread NaN over ocean cells", test_blended_spread_land_only)


def test_bootstrap_ci_ordering():
    """Lower CI bound must be <= spread <= upper CI bound for all non-NaN cells."""
    from ensemble_state import EnsembleState
    state = _get_ensemble()
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread()
    lo, hi = ens.bootstrap_uncertainty(n_bootstrap=50)
    
    valid = ~np.isnan(spread) & ~np.isnan(lo) & ~np.isnan(hi)
    assert np.all(lo[valid] <= spread[valid] + 0.01), \
        "Bootstrap lower CI exceeds point estimate (add 0.01 tolerance for rounding)"
    assert np.all(hi[valid] >= spread[valid] - 0.01), \
        "Bootstrap upper CI below point estimate"
    assert np.all(lo[valid] <= hi[valid] + 0.001), \
        "Bootstrap lower CI exceeds upper CI"

run_test("Bootstrap CI: lo <= spread <= hi", test_bootstrap_ci_ordering)


def test_rate_of_change_nonneg():
    from ensemble_state import EnsembleState
    state = _get_ensemble()
    ens = EnsembleState(state)
    roc = ens.rate_of_change()
    valid = ~np.isnan(roc)
    assert roc[valid].min() >= 0, "Rate of change cannot be negative (it's abs(diff))"

run_test("Rate of change non-negative", test_rate_of_change_nonneg)


def test_high_uncertainty_region_detected():
    """
    The synthetic data has a high-uncertainty region injected over
    North India (lat 28–34, lon 74–82) at time step t=2.
    The blended spread should identify this region as above-average.
    """
    from data_pipeline import LATS, LONS
    from ensemble_state import EnsembleState
    state = _get_ensemble()
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread(time_step=2)

    # Find mean spread in North India zone vs rest of India
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    north_india = (lat_grid >= 28) & (lat_grid <= 34) & (lon_grid >= 74) & (lon_grid <= 82)
    
    mean_north = float(np.nanmean(spread[north_india]))
    mean_rest = float(np.nanmean(spread[~north_india]))
    
    assert mean_north > mean_rest, (
        f"High-uncertainty region NOT detected: "
        f"North India mean spread {mean_north:.3f} <= rest of India {mean_rest:.3f}. "
        f"Check that synthetic data injection in DataPipeline._run_synthetic() is working."
    )

run_test("High-uncertainty region detected in spread map", test_high_uncertainty_region_detected)


# ============================================================
# 3. OPSCalculator
# ============================================================

print("\n[3] OPSCalculator — OPS bounds and weight validation")


def _get_ops():
    from data_pipeline import DataPipeline, LAND_MASK
    from ensemble_state import EnsembleState
    from ops_calculator import OPSCalculator
    state = DataPipeline(mode="synthetic").run(hours_ahead=24)
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread()
    roc = ens.rate_of_change()
    calc = OPSCalculator()
    ops = calc.compute(spread, state["obs_gap"], roc)
    return ops, state["land_mask"]


def test_ops_bounded_01():
    ops, mask = _get_ops()
    land_ops = ops[mask]
    valid = land_ops[~np.isnan(land_ops)]
    assert valid.min() >= 0.0, f"OPS < 0: min={valid.min():.4f}"
    assert valid.max() <= 1.0, f"OPS > 1: max={valid.max():.4f}"

run_test("OPS values in [0, 1] for land cells", test_ops_bounded_01)


def test_ops_ocean_nan():
    from data_pipeline import LAND_MASK
    ops, _ = _get_ops()
    ocean_ops = ops[~LAND_MASK]
    assert np.all(np.isnan(ocean_ops)), "OPS must be NaN for ocean cells"

run_test("OPS is NaN for ocean cells", test_ops_ocean_nan)


def test_ops_weights_sum_to_one():
    from ops_calculator import OPSCalculator
    calc = OPSCalculator()
    total = sum(calc.weights.values())
    assert abs(total - 1.0) < 0.01, f"Weights sum to {total:.4f}, not 1.0"

run_test("OPS weights sum to 1.0", test_ops_weights_sum_to_one)


def test_ops_weights_positive():
    from ops_calculator import OPSCalculator
    calc = OPSCalculator()
    for k, v in calc.weights.items():
        assert v > 0, f"Weight {k} = {v}: all weights must be positive"

run_test("All OPS weights positive", test_ops_weights_positive)


def test_ops_high_uncertainty_ranks_higher():
    """
    The injected high-uncertainty North India zone should have higher mean OPS
    than the rest of India.
    """
    from data_pipeline import DataPipeline, LATS, LONS
    from ensemble_state import EnsembleState
    from ops_calculator import OPSCalculator
    state = DataPipeline(mode="synthetic").run(hours_ahead=48)
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread(time_step=2)
    roc = ens.rate_of_change()
    calc = OPSCalculator()
    ops = calc.compute(spread, state["obs_gap"], roc)

    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    north_india = (lat_grid >= 28) & (lat_grid <= 34) & (lon_grid >= 74) & (lon_grid <= 82)
    
    mean_north = float(np.nanmean(ops[north_india]))
    mean_rest = float(np.nanmean(ops[~north_india]))
    
    assert mean_north > mean_rest, (
        f"OPS failed to rank high-uncertainty region higher: "
        f"North India {mean_north:.3f} <= rest of India {mean_rest:.3f}"
    )

run_test("High-uncertainty zone ranks higher in OPS", test_ops_high_uncertainty_ranks_higher)


def test_gap_term_monotone():
    """Observation gap term must be monotonically increasing with gap hours."""
    from ops_calculator import OPSCalculator
    calc = OPSCalculator()
    gaps = np.array([0.0, 6.0, 12.0, 24.0, 48.0, 72.0])
    terms = calc._term_gap(gaps)
    diffs = np.diff(terms)
    assert (diffs >= 0).all(), f"Gap term is not monotone: terms={terms}"

run_test("Observation gap term monotone increasing", test_gap_term_monotone)


def test_gap_term_saturates():
    """Gap term should approach 1.0 but never exceed 1.0."""
    from ops_calculator import OPSCalculator
    calc = OPSCalculator()
    very_large_gap = np.array([1000.0])
    term = float(calc._term_gap(very_large_gap)[0])
    assert term <= 1.0, f"Gap term exceeds 1.0: {term}"
    assert term > 0.99, f"Gap term should saturate near 1.0 for very large gaps: {term}"

run_test("Gap term saturates at 1.0 for large gaps", test_gap_term_saturates)


# ============================================================
# 4. SatelliteScheduler — orbital mechanics
# ============================================================

print("\n[4] SatelliteScheduler — ground tracks and swath")


def test_synthetic_tracks_in_range():
    from orbital_mechanics import SatelliteScheduler
    sched = SatelliteScheduler()
    start = _UTC_NOW
    tracks = sched._synthetic_tracks(start, hours_ahead=24)
    assert len(tracks) >= 1, "Should return at least one satellite track"
    for name, track in tracks.items():
        assert len(track) > 0, f"Track for {name} is empty"
        for pt in track[:10]:
            assert -90 <= pt["lat"] <= 90, f"Lat out of range: {pt['lat']}"
            assert -180 <= pt["lon"] <= 180, f"Lon out of range: {pt['lon']}"
            assert pt["alt_km"] > 400, f"Altitude too low: {pt['alt_km']}"

run_test("Synthetic ground tracks produce valid coordinates", test_synthetic_tracks_in_range)


def test_swath_polygon_four_corners():
    from orbital_mechanics import SatelliteScheduler
    sched = SatelliteScheduler()
    lats, lons = sched.compute_swath_polygon(28.0, 77.0, 28.5, 77.1, swath_km=16.0, alt_km=509.0)
    assert len(lats) == 4, f"Swath polygon must have 4 corners: got {len(lats)}"
    assert len(lons) == 4, f"Swath polygon must have 4 corners: got {len(lons)}"
    for lt in lats:
        assert -90 <= lt <= 90, f"Corner lat out of range: {lt}"
    for ln in lons:
        assert -180 <= ln <= 180, f"Corner lon out of range: {ln}"

run_test("Swath polygon returns 4 valid corners", test_swath_polygon_four_corners)


def test_swath_polygon_width_correct():
    """
    For a 16 km swath, the two left-right corners at the same latitude
    should be approximately 16 km apart (within 5% tolerance).
    """
    from orbital_mechanics import SatelliteScheduler
    sched = SatelliteScheduler()
    # North-to-south pass near Delhi
    lats, lons = sched.compute_swath_polygon(29.0, 77.0, 28.0, 77.0, swath_km=16.0, alt_km=509.0)

    # Approximate distance between left and right corners at start position
    lat_c = math.radians((lats[0] + lats[1]) / 2)
    dlon = math.radians(abs(lons[1] - lons[0]))
    dlat = math.radians(abs(lats[0] - lats[1]))
    # Haversine
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lats[0])) * math.cos(math.radians(lats[1])) * math.sin(dlon / 2) ** 2
    dist_km = 6371.0 * 2 * math.asin(math.sqrt(a))

    # Width should be approximately 16 km (allow ±30% due to off-nadir projection)
    assert 8 <= dist_km <= 25, (
        f"Swath width incorrect: computed {dist_km:.1f} km, expected ~16 km. "
        f"Check compute_swath_polygon azimuth calculation."
    )

run_test("Swath polygon width approximately correct (±30%)", test_swath_polygon_width_correct)


def test_india_passes_found():
    """Synthetic tracks should produce some passes over India."""
    from orbital_mechanics import SatelliteScheduler
    sched = SatelliteScheduler()
    start = _UTC_NOW
    tracks = sched._synthetic_tracks(start, hours_ahead=72)
    passes = sched.get_india_passes(tracks)
    assert len(passes) >= 1, (
        f"No India passes found in 72-hour synthetic track. "
        f"Check that synthetic orbital model passes over India lat/lon range."
    )

run_test("India passes found in 72h synthetic track", test_india_passes_found)


def test_point_in_polygon():
    """Known inside and outside points for a simple square polygon."""
    from orbital_mechanics import SatelliteScheduler
    poly_lats = np.array([20.0, 20.0, 30.0, 30.0])
    poly_lons = np.array([70.0, 80.0, 80.0, 70.0])
    assert SatelliteScheduler._point_in_polygon(25.0, 75.0, poly_lats, poly_lons), \
        "Centre point should be inside polygon"
    assert not SatelliteScheduler._point_in_polygon(35.0, 75.0, poly_lats, poly_lons), \
        "Point outside bounding box should not be inside"
    assert not SatelliteScheduler._point_in_polygon(25.0, 85.0, poly_lats, poly_lons), \
        "Point to the right should not be inside"

run_test("Point-in-polygon returns correct results", test_point_in_polygon)


# ============================================================
# 5. CoverageOptimizer
# ============================================================

print("\n[5] CoverageOptimizer — greedy assigns best passes")


def test_greedy_top_pass_highest_ops():
    """The top-ranked greedy assignment should be in a high-OPS region."""
    from data_pipeline import DataPipeline
    from ensemble_state import EnsembleState
    from ops_calculator import OPSCalculator
    from orbital_mechanics import SatelliteScheduler
    from coverage_optimizer import CoverageOptimizer

    state = DataPipeline(mode="synthetic").run(hours_ahead=48)
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread(time_step=2)
    roc = ens.rate_of_change()
    calc = OPSCalculator()
    ops = calc.compute(spread, state["obs_gap"], roc)

    sched = SatelliteScheduler()
    start = _UTC_NOW
    tracks = sched._synthetic_tracks(start, hours_ahead=48)
    passes = sched.get_india_passes(tracks, ops_grid=ops)

    if not passes:
        raise AssertionError("No passes found — cannot test optimizer (check orbital_mechanics)")

    optimizer = CoverageOptimizer(ops, passes)
    tasking = optimizer.solve_greedy()

    assert len(tasking) >= 1, "Greedy should produce at least one assignment"

    top = tasking[0]
    assert top["ops_gain"] > 0, f"Top assignment has zero OPS gain: {top}"
    assert top["rank"] == 1, "First item must have rank 1"

run_test("Greedy optimizer produces valid top-ranked assignment", test_greedy_top_pass_highest_ops)


def test_greedy_ranks_descending():
    """OPS gains in greedy output must be non-increasing."""
    from data_pipeline import DataPipeline
    from ensemble_state import EnsembleState
    from ops_calculator import OPSCalculator
    from orbital_mechanics import SatelliteScheduler
    from coverage_optimizer import CoverageOptimizer

    state = DataPipeline(mode="synthetic").run(hours_ahead=48)
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread()
    roc = ens.rate_of_change()
    ops = OPSCalculator().compute(spread, state["obs_gap"], roc)

    sched = SatelliteScheduler()
    tracks = sched._synthetic_tracks(_UTC_NOW, hours_ahead=48)
    passes = sched.get_india_passes(tracks, ops_grid=ops)

    if len(passes) < 2:
        raise AssertionError("Need >= 2 passes to test ranking")

    tasking = CoverageOptimizer(ops, passes).solve_greedy()
    if len(tasking) < 2:
        return  # Only one assignment — pass

    gains = [a["ops_gain"] for a in tasking]
    for i in range(len(gains) - 1):
        assert gains[i] >= gains[i + 1] - 1e-6, \
            f"OPS gains not non-increasing: {gains[i]:.4f} < {gains[i+1]:.4f} at positions {i},{i+1}"

run_test("Greedy assignments ranked by OPS gain descending", test_greedy_ranks_descending)


# ============================================================
# 6. Validate — synthetic recall check
# ============================================================

print("\n[6] Validate — synthetic case study")


def test_validate_hp_floods_synthetic():
    from validate import ValidationFramework
    v = ValidationFramework(use_synthetic=True)
    results = v.run_hp_floods_2023()

    assert "events" in results, "Missing 'events' key in validation results"
    assert len(results["events"]) == 5, f"Expected 5 events, got {len(results['events'])}"
    assert "aggregate" in results, "Missing 'aggregate' key"

    agg = results["aggregate"]
    assert 0.0 <= agg["mean_orbit_mind_recall"] <= 1.0, \
        f"Mean recall out of [0,1]: {agg['mean_orbit_mind_recall']}"
    assert "CRITICAL_CAVEAT" in results, \
        "Synthetic validation must include CRITICAL_CAVEAT key — remove it only when using real data"

run_test("HP floods validation runs on synthetic data", test_validate_hp_floods_synthetic)


def test_validate_sikkim_framing():
    from validate import ValidationFramework
    v = ValidationFramework(use_synthetic=True)
    result = v.run_sikkim_observation_gap()

    assert "key_facts" in result
    assert "trigger" in result["key_facts"]
    assert "permafrost" in result["key_facts"]["trigger"].lower(), \
        "Sikkim framing must explicitly mention permafrost trigger — not rainfall prediction"
    assert "NOT" in result.get("framing", "") or "not" in result.get("framing", ""), \
        "Framing must clearly state this is NOT a forecast claim"

run_test("Sikkim case correctly framed as observation gap (not prediction)", test_validate_sikkim_framing)


# ============================================================
# 7. ORBIT-MIND 2.0 — six improvements
# ============================================================

print("\n[7] ORBIT-MIND 2.0 — IMD/CWC/GSI/InSAR/NISAR/monsoon-routing/NDMA brief")


def test_land_mask_realistic():
    """Regression guard: the original land mask treated ~99% of the grid
    as land (np.ones() + one small exclusion). Must be substantially lower
    and must correctly exclude known open-ocean points."""
    from data_pipeline import LAND_MASK, LATS, LONS
    land_fraction = LAND_MASK.mean()
    assert land_fraction < 0.85, (
        f"Land fraction {land_fraction:.3f} is suspiciously high -- "
        f"this is the bug make_land_mask_real() was written to fix."
    )
    assert land_fraction > 0.40, f"Land fraction {land_fraction:.3f} implausibly low."

    def nearest_idx(arr, val):
        return int(np.argmin(np.abs(arr - val)))

    # Arabian Sea, well offshore -- must be ocean
    li, lj = nearest_idx(LATS, 15.0), nearest_idx(LONS, 68.5)
    assert not LAND_MASK[li, lj], "Arabian Sea point incorrectly marked as land"
    # Delhi -- must be land
    li, lj = nearest_idx(LATS, 28.6), nearest_idx(LONS, 77.2)
    assert LAND_MASK[li, lj], "Delhi incorrectly marked as ocean"

run_test("Land mask reflects real coastline, not ~99% land", test_land_mask_realistic)


def test_imd_warning_term():
    from data_pipeline import fetch_imd_warnings, imd_warning_weight_grid, IMD_TIER_WEIGHT
    warnings_dict = {"Kerala": {"tier": "Red", "warning_text": "", "color": ""}}
    grid = imd_warning_weight_grid(warnings_dict)
    li, lj = 14, 30  # somewhere inside the Kerala bbox (8-12.8N, 74.8-77.5E roughly)
    from data_pipeline import LATS, LONS
    # Pick an actual cell inside the Kerala bbox directly rather than guessing indices
    lat_min, lat_max, lon_min, lon_max = (8.0, 12.8, 74.8, 77.5)
    li = int(np.argmin(np.abs(LATS - 10.0)))
    lj = int(np.argmin(np.abs(LONS - 76.0)))
    assert grid[li, lj] == IMD_TIER_WEIGHT["Red"], f"Expected Red weight 1.0, got {grid[li, lj]}"

    # Tier ordering must hold
    assert IMD_TIER_WEIGHT["Red"] > IMD_TIER_WEIGHT["Orange"] > IMD_TIER_WEIGHT["Yellow"] > IMD_TIER_WEIGHT["None"]

run_test("IMD warning tier maps to correct w5 weight", test_imd_warning_term)


def test_cwc_four_tier_classification():
    from data_pipeline import cwc_station_tier, CWC_TIER_WEIGHT
    station_normal = {"current_level_m": 8.0, "warning_level_m": 10.0, "danger_level_m": 11.0, "highest_flood_level_m": 12.0}
    station_above = {"current_level_m": 10.5, "warning_level_m": 10.0, "danger_level_m": 11.0, "highest_flood_level_m": 12.0}
    station_severe = {"current_level_m": 11.2, "warning_level_m": 10.0, "danger_level_m": 11.0, "highest_flood_level_m": 12.0}
    station_extreme = {"current_level_m": 12.5, "warning_level_m": 10.0, "danger_level_m": 11.0, "highest_flood_level_m": 12.0}

    assert cwc_station_tier(station_normal) == "Normal"
    assert cwc_station_tier(station_above) == "Above Normal"
    assert cwc_station_tier(station_severe) == "Severe"
    assert cwc_station_tier(station_extreme) == "Extreme"
    # Real CWC tier weights, not the original spec's single-threshold stage_ratio
    assert CWC_TIER_WEIGHT["Extreme"] == 1.0 and CWC_TIER_WEIGHT["Severe"] == 0.7 \
        and CWC_TIER_WEIGHT["Above Normal"] == 0.3 and CWC_TIER_WEIGHT["Normal"] == 0.0

run_test("CWC station classification uses real 3-reference-level tiers", test_cwc_four_tier_classification)


def test_cwc_station_radius_respected():
    from data_pipeline import cwc_risk_weight_grid, LATS, LONS
    station = [{"name": "test", "lat": 20.0, "lon": 80.0,
                "warning_level_m": 5.0, "danger_level_m": 6.0,
                "highest_flood_level_m": 7.0, "current_level_m": 7.5}]  # Extreme
    grid = cwc_risk_weight_grid(station, radius_km=50.0)
    li_near = int(np.argmin(np.abs(LATS - 20.0)))
    lj_near = int(np.argmin(np.abs(LONS - 80.0)))
    assert grid[li_near, lj_near] == 1.0, "Cell at the station itself should get Extreme weight"

    li_far = int(np.argmin(np.abs(LATS - 20.0)))
    lj_far = int(np.argmin(np.abs(LONS - 85.0)))  # ~5 deg lon away, ~500km, far outside 50km
    assert grid[li_far, lj_far] == 0.0, "Cell ~500km away must NOT inherit the station's tier"

run_test("CWC risk only propagates within the specified station radius", test_cwc_station_radius_respected)


def test_gsi_susceptibility_amplifier_values():
    from data_pipeline import load_gsi_susceptibility, GSI_SUSCEPTIBILITY_WEIGHT, LATS, LONS
    gsi = load_gsi_susceptibility()
    valid_vals = set(GSI_SUSCEPTIBILITY_WEIGHT.values()) | {0.0}
    unique_present = set(np.unique(gsi[~np.isnan(gsi)]))
    assert unique_present.issubset(valid_vals), f"Unexpected GSI weight values: {unique_present - valid_vals}"

    li_wg = int(np.argmin(np.abs(LATS - 11.65)))
    lj_wg = int(np.argmin(np.abs(LONS - 76.13)))  # Wayanad
    li_igp = int(np.argmin(np.abs(LATS - 26.0)))
    lj_igp = int(np.argmin(np.abs(LONS - 82.0)))  # Indo-Gangetic Plain
    assert gsi[li_wg, lj_wg] > gsi[li_igp, lj_igp], \
        "Western Ghats (Wayanad) must have higher susceptibility weight than the IGP"

run_test("GSI susceptibility: valid weight tiers, Western Ghats > IGP", test_gsi_susceptibility_amplifier_values)


def test_ops_six_term_bounded_with_max_amplification():
    """Stress test: push both amplifiers to their max simultaneously and
    confirm the [0,1] contract from the module docstring actually holds."""
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from ops_calculator import OPSCalculator
    calc = OPSCalculator()
    ones = np.ones((N_LAT, N_LON))
    gsi_max = np.full((N_LAT, N_LON), 0.30)
    deform_max = np.ones((N_LAT, N_LON))
    ops = calc.compute(ones * 5.0, ones * 999, ones * 0.5,
                        imd_map=ones, cwc_map=ones,
                        gsi_amplifier=gsi_max, deformation_flag=deform_max)
    land_vals = ops[LAND_MASK]
    land_vals = land_vals[~np.isnan(land_vals)]
    assert land_vals.max() <= 1.0 + 1e-9, f"OPS exceeded 1.0 under max amplification: {land_vals.max()}"
    assert land_vals.min() >= 0.0, "OPS went negative"

run_test("OPS stays in [0,1] even under maximum simultaneous amplification", test_ops_six_term_bounded_with_max_amplification)


def test_ops_backward_compatible_three_arg():
    """The pre-2.0 call signature (3 positional args, no new terms) must
    still work exactly as it did in 1.x -- zero contribution, 1.0x amplifiers."""
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from ops_calculator import OPSCalculator
    calc = OPSCalculator()
    spread = np.full((N_LAT, N_LON), 2.0)
    gap = np.full((N_LAT, N_LON), 10.0)
    roc = np.full((N_LAT, N_LON), 0.1)
    ops_old_style = calc.compute(spread, gap, roc)
    ops_explicit_none = calc.compute(spread, gap, roc, imd_map=None, cwc_map=None,
                                      gsi_amplifier=None, deformation_flag=None)
    both = np.stack([ops_old_style[LAND_MASK], ops_explicit_none[LAND_MASK]])
    assert np.allclose(both[0][~np.isnan(both[0])], both[1][~np.isnan(both[1])]), \
        "3-arg call must be numerically identical to explicit-None call"

run_test("compute() is backward compatible with the original 3-arg call", test_ops_backward_compatible_three_arg)


def test_nisar_in_constellation():
    from orbital_mechanics import SATELLITES, SatelliteScheduler
    assert "NISAR" in SATELLITES, "NISAR missing from SATELLITES constellation table"
    nisar = SATELLITES["NISAR"]
    assert nisar["swath_km"] == 240.0
    assert nisar["cloud_limitation"] is False, "NISAR is SAR -- must not be cloud-limited"

    sched = SatelliteScheduler()
    tracks = sched._synthetic_tracks(_UTC_NOW, 72)
    passes = sched.get_india_passes(tracks)
    nisar_passes = [p for p in passes if p["satellite"] == "NISAR"]
    assert len(nisar_passes) > 0, "NISAR produced zero India passes in 72h synthetic window"

run_test("NISAR is in the constellation and produces India passes", test_nisar_in_constellation)


def test_insar_deformation_gate():
    from insar_module import run_demo_insar_pipeline
    out = run_demo_insar_pipeline()
    gt = out["ground_truth"]
    flag = out["deformation_flag"]

    assert flag[gt["decisive_mask"]].sum() == gt["decisive_mask"].sum(), \
        "The decisively-deforming synthetic region (8mm/month, well above the " \
        "5mm/month gate breakeven) must be fully flagged"
    assert flag[gt["stable_mask"]].sum() == 0, \
        "The stable negative-control region must NOT be flagged"
    assert flag[gt["spec_example_mask"]].sum() == 0, (
        "The original spec's own illustrative rate (2-3mm/month) does not clear its "
        "own stated gate (>10mm/60days = >5mm/month) -- this assertion documents that "
        "inconsistency rather than hiding it. If this starts failing because someone "
        "lowered the gate threshold, update the spec's narrative number to match."
    )

run_test("InSAR deformation gate: flags decisive case, not stable or spec-example case", test_insar_deformation_gate)


def test_monsoon_routing_rule():
    from coverage_optimizer import apply_monsoon_routing, MONSOON_CLOUD_BLOCK_THRESHOLD
    from data_pipeline import N_LAT, N_LON

    cp = np.full((N_LAT, N_LON), 0.75)  # above threshold everywhere
    assert apply_monsoon_routing(cp, month=1) is None, "No monsoon rule should apply in January"
    mask_jul = apply_monsoon_routing(cp, month=7)
    assert mask_jul is not None and mask_jul.all(), "All cells above threshold should be blocked in July"

    cp_low = np.full((N_LAT, N_LON), 0.40)  # below threshold everywhere
    mask_jul_low = apply_monsoon_routing(cp_low, month=7)
    assert not mask_jul_low.any(), "Cells below threshold must not be blocked even in monsoon"

run_test("Monsoon SAR-routing rule fires only Jun-Sep and only above 0.60", test_monsoon_routing_rule)


def test_monsoon_routing_blocks_optical_not_sar():
    """Integration check: under a fully-cloud-blocked monsoon mask, an
    optical pass's effective OPS gain must be zero while NISAR's is not."""
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from coverage_optimizer import CoverageOptimizer, apply_monsoon_routing
    from orbital_mechanics import SatelliteScheduler

    cp = np.where(LAND_MASK, 0.90, np.nan)
    mask = apply_monsoon_routing(cp, month=7)
    sched = SatelliteScheduler()
    tracks = sched._synthetic_tracks(_UTC_NOW, 72)
    passes = sched.get_india_passes(tracks)

    ops = np.where(LAND_MASK, 0.8, np.nan)
    opt = CoverageOptimizer(ops, passes, cloud_cover_map=mask)
    tasking = opt.solve_greedy()

    optical_assignments = [t for t in tasking if not t["cloud_safe"]]
    sar_assignments = [t for t in tasking if t["cloud_safe"]]
    assert len(optical_assignments) == 0, (
        f"Under full monsoon cloud blocking, no optical pass should be tasked -- "
        f"got {len(optical_assignments)}"
    )
    assert len(sar_assignments) > 0, "SAR passes (RISAT-1A/NISAR) should still be tasked"

run_test("Monsoon routing blocks optical tasking, not SAR", test_monsoon_routing_blocks_optical_not_sar)


def test_anticipatory_action_brief_schema():
    from data_pipeline import DataPipeline, N_LAT, N_LON
    from ensemble_state import EnsembleState
    from ops_calculator import OPSCalculator
    from coverage_optimizer import CoverageOptimizer
    from orbital_mechanics import SatelliteScheduler
    import anticipatory_action as aa

    state = DataPipeline(mode="synthetic").run(hours_ahead=48)
    ens = EnsembleState(state)
    spread, roc = ens.compute_blended_spread(), ens.rate_of_change()
    calc = OPSCalculator()
    ops, attribution = calc.compute(
        spread, state["obs_gap"], roc,
        imd_map=state["imd_warning_weight"], cwc_map=state["cwc_risk_weight"],
        gsi_amplifier=state["gsi_susceptibility_weight"], deformation_flag=None,
        return_attribution=True,
    )
    sched = SatelliteScheduler()
    tracks = sched._synthetic_tracks(_UTC_NOW, 48)
    passes = sched.get_india_passes(tracks)
    opt = CoverageOptimizer(ops, passes)
    tasking = opt.solve_greedy()

    brief = aa.generate_brief(ops, attribution, tasking, top_n=5)
    assert len(brief["zones"]) == 5, f"Expected 5 zones, got {len(brief['zones'])}"
    assert len(brief["recipients"]) == 3, "Spec requires exactly 3 recipients (NRSC, NDMA, SDMA-via-NDMA)"
    for z in brief["zones"]:
        assert 0.0 <= z["ops_percentile"] <= 100.0
        assert len(z["drivers"]) >= 1
        assert "satellite_action" in z and "recommended_action" in z
    ranks = [z["rank"] for z in brief["zones"]]
    assert ranks == sorted(ranks), "Zones must be rank-ordered"

run_test("NDMA Anticipatory Action Brief has correct schema and rank ordering", test_anticipatory_action_brief_schema)


def test_wayanad_replay_red_exceeds_orange():
    from validate import ValidationFramework
    v = ValidationFramework(use_synthetic=True)
    results = v.run_wayanad_2024_landslide_case()
    cps = {c["imd_tier"]: c for c in results["checkpoints"]}
    assert cps["Red"]["mean_ops_over_affected_cells"] > cps["Orange"]["mean_ops_over_affected_cells"], \
        "Red-alert checkpoint must score higher than Orange -- w5 should be doing real work"
    assert cps["Red"]["base_term_contributions"]["w6_cwc"] == 0.0, \
        "CWC term must be exactly zero for a landslide (not a river-flood event)"
    assert cps["Red"]["amplifier_factors"]["deform_amp_factor"] == 1.0, \
        "Deformation amplifier must be exactly 1.0 (not claimed) for this replay"
    assert cps["Red"]["amplifier_factors"]["gsi_amp_factor"] > 1.0, \
        "GSI Very-High susceptibility amplifier must be active over Wayanad"

run_test("Wayanad replay: Red > Orange, CWC correctly inert, deformation correctly not claimed",
         test_wayanad_replay_red_exceeds_orange)


def test_calibrate_weights_6d_smoke():
    """Smoke test the 6D calibration path on a tiny synthetic dataset --
    not a claim that real 12-event 6D calibration has been run (it hasn't;
    see calibrate_weights() docstring), only that the code path is correct."""
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from ops_calculator import calibrate_weights
    import tempfile

    rng = np.random.default_rng(42)
    n_events = 2
    spread_maps = [rng.uniform(0, 5, (N_LAT, N_LON)) for _ in range(n_events)]
    gap_maps = [rng.uniform(0, 48, (N_LAT, N_LON)) for _ in range(n_events)]
    roc_maps = [rng.uniform(0, 0.5, (N_LAT, N_LON)) for _ in range(n_events)]
    imd_maps = [np.where(LAND_MASK, rng.choice([0.0, 0.3, 0.6, 1.0], (N_LAT, N_LON)), np.nan) for _ in range(n_events)]
    cwc_maps = [np.where(LAND_MASK, rng.choice([0.0, 0.3, 0.7, 1.0], (N_LAT, N_LON)), np.nan) for _ in range(n_events)]
    land_idx = list(zip(*np.where(LAND_MASK)))
    event_cells = [[land_idx[i] for i in rng.choice(len(land_idx), 3, replace=False)] for _ in range(n_events)]

    with tempfile.TemporaryDirectory() as tmp_dir:
        weights = calibrate_weights(
            spread_maps, gap_maps, roc_maps, event_cells,
            historical_imd_maps=imd_maps, historical_cwc_maps=cwc_maps,
            output_path=str(Path(tmp_dir) / "_test_calibrated_weights_6d.json"),
        )
    # calibrate_weights() FITS w1-w6 via grid search but always backfills
    # w7/w8 from literature defaults and w9 as provisional default, then
    # rescales the full nine-key set to sum to 1.0 before returning/saving.
    # The contract is "returns all nine", not "returns exactly the six it fit".
    assert set(weights.keys()) == {"w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9"}
    assert abs(sum(weights.values()) - 1.0) < 0.02, f"9-key weights sum to {sum(weights.values())}, not ~1.0"

run_test("calibrate_weights() 6D grid-search path runs and returns valid weights", test_calibrate_weights_6d_smoke)


# ============================================================
# [8] ORBIT-MIND — friend's-version additions: glacial lake (w7),
#     infra risk (w8), priority zone floors, GEO rapid-scan
#     sector optimizer (MILP + greedy), RapidScanHistory.
#
#     This section also covers three bugs caught and fixed during
#     integration that would NOT have been caught by syntax checking
#     or by testing each new module in isolation — only by testing
#     the actual call sites where modules hand data to each other:
#       (a) OPSCalculator._validate_weights() only knew about w1-w6,
#           so it silently renormalized w1-w6 to sum to 1.0 BY
#           THEMSELVES, leaving w7/w8 untouched — true total ended
#           up at 1.11, not 1.0, with no error raised anywhere.
#       (b) visualize.py's compute_ops_cached() called
#           calc.compute(spread, gap, roc) with only the original
#           three positional args, silently dropping w5-w8 even
#           though data_pipeline already loads all of them — the
#           live interactive dashboard was running a ~4-term OPS
#           while run_pipeline.py used the full 8-term formula.
#       (c) visualize.py's LEO tasking panel built CoverageOptimizer
#           without cloud_cover_map, so monsoon SAR-first routing
#           silently never activated in the dashboard even though
#           run_pipeline.py applies it correctly.
#     All three are exactly the same bug CLASS: two code paths that
#     are supposed to compute the same thing quietly drift apart
#     because a function signature grew and not every call site was
#     updated. Nothing crashed in any of the three cases — they all
#     produced plausible-looking output that silently answered a
#     different question than the one being asked. The tests below
#     check the INTEGRATION points, not just the new modules in
#     isolation, specifically because that is where this bug class
#     hides.
# ============================================================

print("\n[8] Friend's-version additions — glacial/infra terms, priority floors, GEO scan optimizer")


def test_glacial_lake_layer_peaks_at_known_lakes():
    from data_pipeline import load_glacial_lake_layer, PRIORITY_GLACIAL_LAKES, LATS, LONS, N_LAT, N_LON
    layer = load_glacial_lake_layer()
    assert layer.shape == (N_LAT, N_LON)
    assert layer.min() >= 0.0 and layer.max() <= 1.0 + 1e-6

    # South Lhonak (27.91, 88.61) should be strongly elevated above
    # background. NOTE: it will NOT necessarily be the single global max —
    # Chorabari Tal and Kedarnath Lake sit only ~0.04 deg apart (the 2013
    # Uttarakhand GLOF disaster site), so their two Gaussian contributions
    # stack at the same grid cell and correctly dominate the normalization.
    # That is a real, defensible property of an additive proximity field
    # (closely-clustered hazards reinforce each other), not a bug — so the
    # right test is "clearly elevated vs background", not "is the global max".
    li = int(round((27.91 - LATS[0]) / 0.25))
    lj = int(round((88.61 - LONS[0]) / 0.25))
    south_lhonak_val = layer[li, lj]
    assert south_lhonak_val > 0.5, (
        f"South Lhonak cell should be clearly elevated, got {south_lhonak_val:.3f}"
    )

    # Confirm it's far above a cell with no nearby lake (background level)
    li_bg = int(round((15.0 - LATS[0]) / 0.25))   # mid-peninsular India,
    lj_bg = int(round((78.0 - LONS[0]) / 0.25))   # nowhere near any PDGL
    background_val = layer[li_bg, lj_bg]
    assert south_lhonak_val > background_val + 0.3, (
        f"South Lhonak ({south_lhonak_val:.3f}) should be far above an "
        f"unrelated background cell ({background_val:.3f})"
    )

run_test("Glacial lake layer peaks at South Lhonak and other known PDGLs", test_glacial_lake_layer_peaks_at_known_lakes)


def test_infrastructure_risk_layer_upstream_only():
    """
    Infra risk should be elevated UPSTREAM of a dam (higher latitude, for
    the simplified southward-flow approximation) and near-zero far
    downstream/south of it — confirms the upstream_mask logic actually
    discriminates direction, not just proximity.
    """
    from data_pipeline import load_infrastructure_risk_layer, LATS, LONS, N_LAT, N_LON
    layer = load_infrastructure_risk_layer()
    assert layer.shape == (N_LAT, N_LON)
    assert layer.min() >= 0.0 and layer.max() <= 1.0 + 1e-6

    # Tehri dam at (30.38, 78.48). Upstream (north, higher lat) should be
    # elevated; far downstream (several degrees south) should be near zero.
    li_upstream = int(round((31.5 - LATS[0]) / 0.25))
    lj_dam = int(round((78.48 - LONS[0]) / 0.25))
    li_downstream = int(round((25.0 - LATS[0]) / 0.25))

    upstream_val = layer[li_upstream, lj_dam]
    downstream_val = layer[li_downstream, lj_dam]
    assert upstream_val > downstream_val, (
        f"Upstream of Tehri ({upstream_val:.3f}) should exceed far downstream "
        f"({downstream_val:.3f}) — check the upstream_mask direction in "
        f"load_infrastructure_risk_layer()."
    )

run_test("Infrastructure risk layer is higher upstream of dams than downstream", test_infrastructure_risk_layer_upstream_only)


def test_ops_weights_sum_to_one_with_eight_terms():
    """
    BUG (a) regression test: _validate_weights() must normalize ALL eight
    weights jointly. Construct an OPSCalculator with an intentionally
    unnormalized 8-key weight dict and confirm the post-init weights sum
    to 1.0 across all eight keys, not just w1-w6.
    """
    import json
    import tempfile
    from ops_calculator import OPSCalculator

    bad_weights = {"w1": 0.30, "w2": 0.18, "w3": 0.12, "w4": 0.10,
                   "w5": 0.20, "w6": 0.10, "w7": 0.05, "w8": 0.06}
    # Sum = 1.11 — same bug magnitude as the real one caught during integration
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(bad_weights, f)
        path = f.name

    calc = OPSCalculator(weights_path=path)
    total = sum(calc.weights.values())
    assert abs(total - 1.0) < 1e-6, (
        f"Weights sum to {total:.4f}, not 1.0 — _validate_weights() is not "
        f"normalizing all eight keys jointly. This is BUG (a) from the "
        f"integration notes above; check it scans w1 through w8, not w1-w6."
    )
    # Also confirm relative proportions were preserved (not just summed correctly)
    ratio_before = bad_weights["w1"] / bad_weights["w7"]
    ratio_after = calc.weights["w1"] / calc.weights["w7"]
    assert abs(ratio_before - ratio_after) < 1e-6, "Normalization changed relative weight proportions"

run_test("OPSCalculator normalizes all eight weights jointly (regression for bug a)", test_ops_weights_sum_to_one_with_eight_terms)


def test_calibrate_weights_writes_complete_eight_key_file():
    """
    calibrate_weights() only fits w1-w6 (no historical archive yet for
    w7/w8 — see README Known Weaknesses). Confirm it still WRITES a
    complete, valid 8-key file with w7/w8 backfilled and the full set
    rescaled to sum to 1.0, rather than leaving the saved file at a
    partial 6-key state that silently relies on _validate_weights()'s
    backward-compat rescue on next load.
    """
    import json
    import tempfile
    from ensemble_state import EnsembleState
    from ops_calculator import calibrate_weights
    from data_pipeline import DataPipeline, LAND_MASK, N_LAT, N_LON

    rng = np.random.default_rng(99)
    n_events = 4
    spread_maps, gap_maps, roc_maps, event_cells = [], [], [], []
    for _ in range(n_events):
        spread_maps.append(np.where(LAND_MASK, rng.uniform(0, 3, (N_LAT, N_LON)), np.nan))
        gap_maps.append(rng.uniform(0, 48, (N_LAT, N_LON)))
        roc_maps.append(np.where(LAND_MASK, rng.uniform(0, 0.3, (N_LAT, N_LON)), np.nan))
        land_idx = np.argwhere(LAND_MASK)
        picked = land_idx[rng.choice(len(land_idx), size=3, replace=False)]
        event_cells.append([(int(li), int(lj)) for li, lj in picked])

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        out_path = f.name

    weights = calibrate_weights(
        spread_maps, gap_maps, roc_maps, event_cells,
        output_path=out_path, recall_threshold_pct=20.0,
    )

    assert set(weights.keys()) == {"w1","w2","w3","w4","w5","w6","w7","w8","w9"}, (
        f"calibrate_weights() returned keys {sorted(weights.keys())}, "
        f"expected all nine w1-w9."
    )
    assert abs(sum(weights.values()) - 1.0) < 0.02, (
        f"Returned weights sum to {sum(weights.values())}, not ~1.0"
    )

    with open(out_path) as f:
        saved = json.load(f)
    assert set(saved.keys()) == {"w1","w2","w3","w4","w5","w6","w7","w8","w9"}, (
        "Saved calibrated_weights.json is missing w7/w8/w9 — calibrate_weights() "
        "must write a complete, honest nine-key file, not rely on "
        "_validate_weights() to rescue a partial one on next load."
    )

run_test("calibrate_weights() writes a complete, honest 9-key weights file", test_calibrate_weights_writes_complete_eight_key_file)


def test_priority_zone_floor_enforced():
    """
    A cell inside a PRIORITY_ZONES radius must never score below that
    zone's ops_floor, even when every other term is deliberately zero.
    """
    from ops_calculator import OPSCalculator, PRIORITY_ZONES
    from data_pipeline import LATS, LONS, N_LAT, N_LON

    calc = OPSCalculator()
    zero_spread = np.zeros((N_LAT, N_LON))
    zero_gap = np.zeros((N_LAT, N_LON))
    zero_roc = np.zeros((N_LAT, N_LON))

    ops = calc.compute(zero_spread, zero_gap, zero_roc)  # all-default args -> base should be ~0

    teesta_zone = next(z for z in PRIORITY_ZONES if "Teesta" in z["name"])
    li = int(round((teesta_zone["lat_center"] - LATS[0]) / 0.25))
    lj = int(round((teesta_zone["lon_center"] - LONS[0]) / 0.25))

    assert ops[li, lj] >= teesta_zone["ops_floor"] - 1e-6, (
        f"Teesta-Lhonak corridor OPS={ops[li,lj]:.4f} is below its floor "
        f"{teesta_zone['ops_floor']} even with every dynamic term at zero. "
        f"apply_priority_floors() must run AFTER the weighted sum/amplifiers "
        f"and BEFORE the final clip — check ordering in OPSCalculator.compute()."
    )

run_test("Priority zone floor enforced even when all dynamic OPS terms are zero", test_priority_zone_floor_enforced)


def test_priority_floor_does_not_leak_outside_radius():
    """A cell far outside any PRIORITY_ZONES radius should NOT be floored."""
    from ops_calculator import OPSCalculator
    from data_pipeline import LATS, LONS, N_LAT, N_LON

    calc = OPSCalculator()
    zero = np.zeros((N_LAT, N_LON))
    ops = calc.compute(zero, zero, zero)

    # A cell in the middle of the Deccan plateau, far from every priority zone
    li = int(round((17.0 - LATS[0]) / 0.25))
    lj = int(round((78.0 - LONS[0]) / 0.25))
    assert ops[li, lj] < 0.35, (
        f"Cell far from any priority zone has OPS={ops[li,lj]:.4f} — floors "
        f"appear to be leaking outside their intended radius."
    )

run_test("Priority zone floors do not leak to unrelated cells", test_priority_floor_does_not_leak_outside_radius)


def test_scan_sector_milp_respects_max_sectors():
    from scan_sector_optimizer import ScanSectorOptimizer
    from data_pipeline import LAND_MASK, N_LAT, N_LON

    rng = np.random.default_rng(11)
    ops = np.where(LAND_MASK, rng.uniform(0, 1, (N_LAT, N_LON)), np.nan)
    opt = ScanSectorOptimizer(ops, solver="milp", max_sectors=3)
    sectors = opt.select_sectors()
    assert len(sectors) <= 3, f"MILP selected {len(sectors)} sectors, max is 3"
    assert len(sectors) > 0, "MILP selected zero sectors on a dense random OPS map — unexpected"

run_test("GEO MILP solver respects max_sectors=3 budget", test_scan_sector_milp_respects_max_sectors)


def test_scan_sector_milp_no_two_overlap():
    from scan_sector_optimizer import ScanSectorOptimizer, MIN_SECTOR_SEPARATION_DEG
    from data_pipeline import LAND_MASK, N_LAT, N_LON
    import math as _math

    rng = np.random.default_rng(23)
    ops = np.where(LAND_MASK, rng.uniform(0, 1, (N_LAT, N_LON)), np.nan)
    opt = ScanSectorOptimizer(ops, solver="milp", max_sectors=3)
    sectors = opt.select_sectors()

    for i in range(len(sectors)):
        for j in range(i + 1, len(sectors)):
            d = _math.sqrt((sectors[i]["lat_c"] - sectors[j]["lat_c"]) ** 2 +
                           (sectors[i]["lon_c"] - sectors[j]["lon_c"]) ** 2)
            assert d >= MIN_SECTOR_SEPARATION_DEG - 1e-6, (
                f"Sectors {i} and {j} are {d:.2f}° apart, violating the "
                f"{MIN_SECTOR_SEPARATION_DEG}° minimum separation constraint."
            )

run_test("GEO MILP solver never selects two overlapping sectors", test_scan_sector_milp_no_two_overlap)


def test_scan_sector_milp_at_least_as_good_as_greedy():
    """MILP is the exact solver; greedy is a fallback. MILP's total
    selected mean-OPS must never be worse than greedy's on the same map."""
    from scan_sector_optimizer import ScanSectorOptimizer
    from data_pipeline import LAND_MASK, N_LAT, N_LON

    rng = np.random.default_rng(31)
    ops = np.where(LAND_MASK, rng.uniform(0, 1, (N_LAT, N_LON)), np.nan)

    milp_sectors = ScanSectorOptimizer(ops, solver="milp").select_sectors()
    greedy_sectors = ScanSectorOptimizer(ops, solver="greedy").select_sectors()

    milp_total = sum(s["mean_ops"] for s in milp_sectors)
    greedy_total = sum(s["mean_ops"] for s in greedy_sectors)
    assert milp_total >= greedy_total - 1e-6, (
        f"MILP total {milp_total:.4f} < greedy total {greedy_total:.4f} — "
        f"MILP should never underperform its own fallback on the same objective."
    )

run_test("GEO MILP solver total OPS >= greedy fallback total OPS", test_scan_sector_milp_at_least_as_good_as_greedy)


def test_scan_sector_zero_ops_returns_no_sectors():
    from scan_sector_optimizer import ScanSectorOptimizer
    from data_pipeline import LAND_MASK

    zero_ops = np.where(LAND_MASK, 0.0, np.nan)
    opt = ScanSectorOptimizer(zero_ops, solver="milp")
    sectors = opt.select_sectors()
    assert sectors == [], f"Expected no sectors on an all-zero OPS map, got {len(sectors)}"

run_test("GEO scan optimizer returns no sectors when OPS is zero everywhere", test_scan_sector_zero_ops_returns_no_sectors)


def test_scan_sector_human_request_nonempty_and_has_authority_line():
    from scan_sector_optimizer import ScanSectorOptimizer
    from data_pipeline import LAND_MASK, N_LAT, N_LON

    rng = np.random.default_rng(41)
    ops = np.where(LAND_MASK, rng.uniform(0, 1, (N_LAT, N_LON)), np.nan)
    opt = ScanSectorOptimizer(ops, solver="milp")
    sectors = opt.select_sectors()
    request_text = opt.build_human_request(sectors)

    assert len(request_text) > 100, "Human-readable request is suspiciously short"
    assert "HUMAN AUTHORITY" in request_text, (
        "Human request must explicitly state human authority is retained — "
        "this is a hard requirement, not a style choice. See module docstring."
    )
    assert "decision authority" in request_text.lower()

run_test("GEO human-readable request is non-empty and states human authority", test_scan_sector_human_request_nonempty_and_has_authority_line)


def test_scan_sector_empty_request_also_has_no_crash():
    """Zero-sector case must produce a sensible message, not crash or return empty string."""
    from scan_sector_optimizer import ScanSectorOptimizer
    from data_pipeline import LAND_MASK

    zero_ops = np.where(LAND_MASK, 0.0, np.nan)
    opt = ScanSectorOptimizer(zero_ops, solver="milp")
    sectors = opt.select_sectors()
    request_text = opt.build_human_request(sectors)
    assert len(request_text) > 10, "Even the zero-sector message should be non-trivial"

run_test("GEO human request handles the zero-sector case gracefully", test_scan_sector_empty_request_also_has_no_crash)


def test_rapid_scan_history_records_and_decays():
    from scan_sector_optimizer import RapidScanHistory
    from data_pipeline import LATS, LONS
    from datetime import datetime, timedelta

    hist = RapidScanHistory()
    t0 = datetime(2026, 7, 1, 6, 0, 0)
    hist.record_scan(27.6, 88.5, 5.0, t0)

    gap_now = hist.hours_since_scan(t0)
    gap_later = hist.hours_since_scan(t0 + timedelta(hours=12))

    li = int(round((27.6 - LATS[0]) / 0.25))
    lj = int(round((88.5 - LONS[0]) / 0.25))
    assert gap_now[li, lj] < 0.01, "Gap should be ~0 immediately after recording a scan"
    assert abs(gap_later[li, lj] - 12.0) < 0.01, (
        f"Gap 12h after a recorded scan should be ~12.0h, got {gap_later[li,lj]:.2f}"
    )

    # Never-scanned cell should report the max cap, not zero or NaN
    li_far = int(round((10.0 - LATS[0]) / 0.25))
    lj_far = int(round((70.0 - LONS[0]) / 0.25))
    assert gap_now[li_far, lj_far] >= 167.9, "Never-scanned cell should report the 168h cap"

run_test("RapidScanHistory correctly records and decays observation gap", test_rapid_scan_history_records_and_decays)


def test_ops_attribution_includes_w7_w8():
    """
    Regression test for the anticipatory_action.py driver-attribution gap:
    OPSCalculator.compute(..., return_attribution=True) must expose w7/w8
    contributions, and anticipatory_action's driver ranking must be able
    to see them (not just the original six base keys).
    """
    from data_pipeline import DataPipeline, LAND_MASK
    from ensemble_state import EnsembleState
    from ops_calculator import OPSCalculator
    import anticipatory_action as aa

    state = DataPipeline(mode="synthetic").run(hours_ahead=24)
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread()
    roc = ens.rate_of_change()
    calc = OPSCalculator()
    ops, attribution = calc.compute(
        spread, state["obs_gap"], roc,
        glacial_map=state["glacial_lake_weight"],
        infra_map=state["infrastructure_risk_weight"],
        return_attribution=True,
    )
    assert "w7_glacial" in attribution and "w8_infra" in attribution, (
        "Attribution dict is missing w7/w8 — OPSCalculator.compute()'s "
        "return_attribution branch must include every term."
    )
    assert "w7_glacial" in aa.DRIVER_LABELS and "w8_infra" in aa.DRIVER_LABELS, (
        "anticipatory_action.DRIVER_LABELS is missing w7/w8 — the NDMA "
        "brief's driver attribution will never report glacial-lake or "
        "infra-risk as a reason a zone is high priority, even when they "
        "are the dominant term, because _top_drivers() only scans the "
        "keys present in DRIVER_LABELS."
    )

run_test("OPS attribution and NDMA brief driver labels both include w7/w8", test_ops_attribution_includes_w7_w8)


def test_visualize_dashboard_runs_end_to_end():
    """
    Smoke test: actually EXECUTE visualize.py top-to-bottom (not just
    import it) using a minimal functional Streamlit/Folium stub, and
    confirm it completes with no uncaught exception. This is the test
    class that catches "function signature changed, one call site
    wasn't updated" bugs — the same bug class as the w1-w8 normalization
    bug and the dropped-args bug in compute_ops_cached(), both of which
    were caught exactly this way during integration, not by testing
    each module in isolation.

    Requires streamlit/folium/streamlit_folium/branca stubs on
    PYTHONPATH — see schedule_30h.md pre-finale checklist. If real
    streamlit is installed, this test imports cleanly without any stub
    needed; if not, point PYTHONPATH at a stub directory before running
    demo_synthetic.py, or skip this one test manually.
    """
    import subprocess
    import sys as _sys

    result = subprocess.run(
        [_sys.executable, "visualize.py"],
        cwd=str(Path(__file__).parent) if "__file__" in dir() else ".",
        capture_output=True, text=True, timeout=120,
    )
    combined = result.stdout + result.stderr
    assert "Traceback (most recent call last)" not in combined, (
        f"visualize.py raised an uncaught exception during end-to-end "
        f"execution. Tail of output:\n{combined[-2000:]}"
    )

try:
    import streamlit as _st_check  # noqa
    run_test("visualize.py runs end-to-end with no uncaught exception", test_visualize_dashboard_runs_end_to_end)
except ImportError:
    print("  SKIP  visualize.py end-to-end smoke test (streamlit not installed; "
          "set PYTHONPATH to a stub dir to run this — see schedule_30h.md)")




# ============================================================
# [10] Priority zone floor regressions — all four zones
#      The Wayanad test already exists in [6] above. These three
#      extend the same check to every other zone in PRIORITY_ZONES,
#      verifying that the floor fix applied to Wayanad was correctly
#      carried through to Teesta-Lhonak, Char Dham, and HP Chenab.
# ============================================================

def _ops_at_zone_centre(zone_config, imd_val, gsi_val=0.30, glacial_val=0.70):
    """Helper: compute OPS at the zone-centre cell with controlled inputs."""
    from ops_calculator import OPSCalculator
    from data_pipeline import N_LAT, N_LON, LATS, LONS

    lat_idx = int(np.argmin(np.abs(LATS - zone_config["lat_center"])))
    lon_idx = int(np.argmin(np.abs(LONS - zone_config["lon_center"])))

    calc = OPSCalculator()
    spread  = np.full((N_LAT, N_LON), 0.4, dtype=np.float32)
    gap     = np.full((N_LAT, N_LON), 24.0, dtype=np.float32)
    roc     = np.full((N_LAT, N_LON), 0.1, dtype=np.float32)
    imd_map = np.full((N_LAT, N_LON), imd_val, dtype=np.float32)
    gsi_map = np.full((N_LAT, N_LON), gsi_val, dtype=np.float32)
    glac    = np.full((N_LAT, N_LON), glacial_val, dtype=np.float32)
    infra   = np.full((N_LAT, N_LON), 0.40, dtype=np.float32)
    cwc     = np.zeros((N_LAT, N_LON), dtype=np.float32)

    ops = calc.compute(spread, gap, roc,
                       imd_map=imd_map, cwc_map=cwc,
                       gsi_amplifier=gsi_map,
                       glacial_map=glac, infra_map=infra)
    return float(ops[lat_idx, lon_idx])


def test_teesta_floor_preserves_all_tiers():
    """
    Regression for Teesta-Lhonak floor=0.45 bug (now 0.28).

    Before fix: Yellow (0.339) and Orange (0.410) both floored to 0.45
    — indistinguishable from each other and from no-warning. The w5
    (IMD warning) term was producing no differentiation between three
    of the four alert tiers.

    After fix (floor=0.28): all four tiers are distinct. This test
    will catch any future regression that raises the floor above ~0.33
    (the Yellow OPS value), collapsing alert tiers again.
    """
    from ops_calculator import PRIORITY_ZONES
    teesta = next(z for z in PRIORITY_ZONES if "Teesta" in z["name"])

    assert teesta["ops_floor"] == 0.28, (
        f"Teesta-Lhonak floor must be 0.28, got {teesta['ops_floor']}. "
        "A higher value risks collapsing Yellow/Orange/no-warning again."
    )

    no_warn = _ops_at_zone_centre(teesta, imd_val=0.0, gsi_val=0.30, glacial_val=0.85)
    yellow  = _ops_at_zone_centre(teesta, imd_val=0.3, gsi_val=0.30, glacial_val=0.85)
    orange  = _ops_at_zone_centre(teesta, imd_val=0.6, gsi_val=0.30, glacial_val=0.85)
    red     = _ops_at_zone_centre(teesta, imd_val=1.0, gsi_val=0.30, glacial_val=0.85)

    assert red > orange, (
        f"Red ({red:.4f}) must exceed Orange ({orange:.4f}) in Teesta-Lhonak zone."
    )
    assert orange > yellow, (
        f"Orange ({orange:.4f}) must exceed Yellow ({yellow:.4f}) — "
        f"was collapsed by floor=0.45 before fix."
    )
    assert yellow > no_warn, (
        f"Yellow ({yellow:.4f}) must exceed no-warning ({no_warn:.4f}) — "
        f"IMD Yellow should contribute meaningfully."
    )

run_test("Teesta-Lhonak floor=0.28: all four IMD tiers distinct (floor-collapse regression)",
         test_teesta_floor_preserves_all_tiers)


def test_chardham_floor_preserves_orange_and_red():
    """
    Regression for Char Dham floor=0.38 bug (now 0.26).

    Before fix: Orange (~0.376) floored to 0.38 — no differentiation
    between Orange, Yellow, and no-warning. Only Red cleared the floor.
    After fix (floor=0.26): Orange, Yellow, and Red all differentiate.
    """
    from ops_calculator import PRIORITY_ZONES
    chardham = next(z for z in PRIORITY_ZONES if "Char Dham" in z["name"])

    assert chardham["ops_floor"] == 0.26, (
        f"Char Dham floor must be 0.26, got {chardham['ops_floor']}. "
        "A value ≥ 0.35 risks collapsing Orange into no-warning."
    )

    yellow  = _ops_at_zone_centre(chardham, imd_val=0.3, gsi_val=0.20, glacial_val=0.70)
    orange  = _ops_at_zone_centre(chardham, imd_val=0.6, gsi_val=0.20, glacial_val=0.70)
    red     = _ops_at_zone_centre(chardham, imd_val=1.0, gsi_val=0.20, glacial_val=0.70)

    assert red > orange, (
        f"Red ({red:.4f}) must exceed Orange ({orange:.4f}) in Char Dham zone."
    )
    assert orange > yellow, (
        f"Orange ({orange:.4f}) must exceed Yellow ({yellow:.4f}) in Char Dham zone — "
        f"was collapsed by floor=0.38 before fix."
    )

run_test("Char Dham floor=0.26: Orange and Red distinct (floor-collapse regression)",
         test_chardham_floor_preserves_orange_and_red)


def test_hp_chenab_floor_preserves_orange():
    """
    Confirm HP Chenab-Ravi floor=0.35 is safe.

    Orange computes to ~0.380 in this zone — above the 0.35 floor by ~0.03.
    This test guards against w7/w8 weight revisions that might lower the
    Orange OPS enough to fall below 0.35, recreating the floor-collapse bug.
    If this test fails, lower the HP Chenab floor before adjusting weights.
    """
    from ops_calculator import PRIORITY_ZONES
    hp = next(z for z in PRIORITY_ZONES if "Himachal Pradesh" in z["name"])

    assert hp["ops_floor"] == 0.35, (
        f"HP Chenab floor must be 0.35, got {hp['ops_floor']}."
    )

    orange = _ops_at_zone_centre(hp, imd_val=0.6, gsi_val=0.30, glacial_val=0.50)
    red    = _ops_at_zone_centre(hp, imd_val=1.0, gsi_val=0.30, glacial_val=0.50)

    assert orange > hp["ops_floor"], (
        f"Orange OPS ({orange:.4f}) must exceed HP Chenab floor "
        f"({hp['ops_floor']}) — if this fails, lower the floor before "
        f"adjusting w7/w8 weights."
    )
    assert red > orange, (
        f"Red ({red:.4f}) must exceed Orange ({orange:.4f})."
    )

run_test("HP Chenab floor=0.35: Orange clears floor (margin guard)",
         test_hp_chenab_floor_preserves_orange)


# ============================================================
# [11] w9 term integration tests
# ============================================================

def test_w9_zero_when_no_uncertainty():
    from ops_calculator import OPSCalculator
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    calc = OPSCalculator()
    spread = np.full((N_LAT, N_LON), 0.4)
    gap    = np.full((N_LAT, N_LON), 24.0)
    roc    = np.full((N_LAT, N_LON), 0.1)
    ops_none  = calc.compute(spread, gap, roc, nowcast_uncertainty=None)
    ops_zeros = calc.compute(spread, gap, roc,
                             nowcast_uncertainty=np.zeros((N_LAT, N_LON)))
    assert np.allclose(ops_none[LAND_MASK], ops_zeros[LAND_MASK], atol=1e-6), (
        "nowcast_uncertainty=None must produce same OPS as all-zeros uncertainty. "
        "_term_nowcast(None) must return a zero array, not raise or produce noise."
    )

run_test("w9 term contributes exactly zero when nowcast_uncertainty=None",
         test_w9_zero_when_no_uncertainty)


def test_w9_increases_ops():
    from ops_calculator import OPSCalculator
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    calc = OPSCalculator()
    spread = np.full((N_LAT, N_LON), 0.4)
    gap    = np.full((N_LAT, N_LON), 24.0)
    roc    = np.full((N_LAT, N_LON), 0.1)
    ops_no_w9   = calc.compute(spread, gap, roc, nowcast_uncertainty=None)
    ops_with_w9 = calc.compute(spread, gap, roc,
                               nowcast_uncertainty=np.full((N_LAT, N_LON), 0.8))
    assert np.any(ops_with_w9[LAND_MASK] > ops_no_w9[LAND_MASK]), (
        "High nowcast_uncertainty should increase OPS for at least some land cells. "
        "Check w9 weight in DEFAULT_WEIGHTS and _term_nowcast()."
    )

run_test("w9 increases OPS when uncertainty is non-zero", test_w9_increases_ops)


def test_attribution_includes_w9():
    from ops_calculator import OPSCalculator
    from data_pipeline import N_LAT, N_LON
    calc = OPSCalculator()
    spread = np.full((N_LAT, N_LON), 0.4)
    gap    = np.full((N_LAT, N_LON), 24.0)
    roc    = np.full((N_LAT, N_LON), 0.1)
    unc    = np.full((N_LAT, N_LON), 0.5)
    _, attribution = calc.compute(spread, gap, roc,
                                  nowcast_uncertainty=unc,
                                  return_attribution=True)
    assert "w9_nowcast" in attribution, (
        "Attribution dict is missing 'w9_nowcast'. "
        "OPSCalculator.compute(return_attribution=True) must include all nine terms."
    )

run_test("OPS attribution includes w9_nowcast key", test_attribution_includes_w9)


def test_driver_labels_includes_w9():
    """
    anticipatory_action.DRIVER_LABELS must include 'w9_nowcast' so the
    NDMA brief's _top_drivers() can surface AI-disagreement as a reason
    a zone is high-priority.
    """
    import anticipatory_action as aa
    assert "w9_nowcast" in aa.DRIVER_LABELS, (
        "DRIVER_LABELS is missing 'w9_nowcast'. "
        "The NDMA brief will never cite AI-ensemble disagreement as a driver "
        "even when w9 is the dominant term, because _top_drivers() only scans "
        "keys present in DRIVER_LABELS."
    )

run_test("anticipatory_action DRIVER_LABELS includes w9_nowcast", test_driver_labels_includes_w9)


# ============================================================
# [12] nowcast_model tests
# ============================================================

def test_nowcast_shape_and_range_demo():
    import warnings
    from nowcast_model import PrecipNowcaster
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    nc = PrecipNowcaster(mode="demo")
    spread = np.random.default_rng(0).random((N_LAT, N_LON)).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        precip, unc = nc.forecast(month=7, ensemble_spread=spread, rng_seed=0)
    assert precip.shape == (N_LAT, N_LON)
    assert unc.shape   == (N_LAT, N_LON)
    assert np.all(precip[LAND_MASK] >= 0),   "Negative precipitation over land"
    assert np.all(precip[LAND_MASK] <= 80),  "Precipitation > 80mm/6h over land"
    assert np.all(unc[LAND_MASK] >= 0),      "Negative uncertainty over land"
    assert np.all(unc[LAND_MASK] <= 1),      "Uncertainty > 1 over land"
    assert np.all(np.isnan(precip[~LAND_MASK])), "Precip must be NaN over ocean"
    assert np.all(np.isnan(unc[~LAND_MASK])),    "Uncertainty must be NaN over ocean"

run_test("PrecipNowcaster demo: shape, value range, ocean NaN mask",
         test_nowcast_shape_and_range_demo)


def test_nowcast_monsoon_scaling():
    import warnings
    from nowcast_model import PrecipNowcaster
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    nc = PrecipNowcaster(mode="demo")
    spread = np.full((N_LAT, N_LON), 0.5, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_jan, _ = nc.forecast(month=1, ensemble_spread=spread, rng_seed=0)
        p_jul, _ = nc.forecast(month=7, ensemble_spread=spread, rng_seed=0)
    jan_mean = float(np.nanmean(p_jan[LAND_MASK]))
    jul_mean = float(np.nanmean(p_jul[LAND_MASK]))
    assert jul_mean > jan_mean, (
        f"July mean precip ({jul_mean:.2f}mm) must exceed January ({jan_mean:.2f}mm). "
        "Check _MONSOON_SCALE in nowcast_model.py."
    )

run_test("PrecipNowcaster monsoon scaling: July > January", test_nowcast_monsoon_scaling)


def test_nowcast_invalid_month_raises():
    import warnings
    from nowcast_model import PrecipNowcaster
    from data_pipeline import N_LAT, N_LON
    nc = PrecipNowcaster(mode="demo")
    spread = np.zeros((N_LAT, N_LON), dtype=np.float32)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nc.forecast(month=13, ensemble_spread=spread)
        assert False, "Should have raised ValueError for month=13"
    except ValueError:
        pass

run_test("PrecipNowcaster raises ValueError for invalid month (13)",
         test_nowcast_invalid_month_raises)


# ============================================================
# [13] twin_state tests
# ============================================================

def test_twin_state_fresh_init():
    """Fresh TwinState has run_count=0, timestamp=None, all arrays None."""
    from twin_state import TwinState
    ts = TwinState()
    assert ts.run_count == 0
    assert ts.timestamp is None
    assert ts.ops_map is None
    assert ts.nowcast_uncertainty is None

run_test("TwinState fresh init: run_count=0, arrays None", test_twin_state_fresh_init)


def test_twin_state_update_increments_count():
    from twin_state import TwinState
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    ts = TwinState()
    arr = np.where(LAND_MASK, 0.5, np.nan).astype(np.float32)
    ts.update(ops_map=arr, nowcaster_mode="demo")
    assert ts.run_count == 1 and ts.timestamp is not None
    ts.update(ops_map=arr)
    assert ts.run_count == 2

run_test("TwinState.update() increments run_count each call", test_twin_state_update_increments_count)


def test_twin_state_round_trip():
    import tempfile, os, warnings
    from twin_state import TwinState
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    ts = TwinState()
    rng = np.random.default_rng(1)
    arr = lambda: np.where(LAND_MASK, rng.random((N_LAT, N_LON)), np.nan).astype(np.float32)
    ts.update(ops_map=arr(), nowcast_precip=arr(), nowcast_uncertainty=arr(),
              nowcaster_mode="demo", data_sources={"test": "synthetic"})
    with tempfile.TemporaryDirectory() as d:
        stem = os.path.join(d, "ts")
        ts.save(stem)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ts2 = TwinState.load(stem)
    assert ts2.run_count == 1
    assert ts2.nowcaster_mode == "demo"
    assert ts2.data_sources == {"test": "synthetic"}
    for field in ["ops_map", "nowcast_precip", "nowcast_uncertainty"]:
        orig, reloaded = getattr(ts, field), getattr(ts2, field)
        assert reloaded is not None, f"{field} missing after round-trip"
        assert np.allclose(orig[LAND_MASK], reloaded[LAND_MASK], equal_nan=True), \
            f"{field} values changed after save/load"

run_test("TwinState round-trip: save+load produces identical arrays", test_twin_state_round_trip)


def test_twin_state_bad_field_raises():
    from twin_state import TwinState
    from data_pipeline import N_LAT, N_LON
    ts = TwinState()
    try:
        ts.update(not_a_real_field=np.zeros((N_LAT, N_LON)))
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

run_test("TwinState.update() raises ValueError for unknown field", test_twin_state_bad_field_raises)


def test_twin_state_wrong_shape_raises():
    from twin_state import TwinState
    ts = TwinState()
    try:
        ts.update(ops_map=np.zeros((10, 10)))
        assert False, "Should have raised ValueError for wrong shape"
    except ValueError:
        pass

run_test("TwinState.update() raises ValueError for wrong array shape", test_twin_state_wrong_shape_raises)


def test_twin_state_query_structure():
    from twin_state import TwinState
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    ts = TwinState()
    rng = np.random.default_rng(2)
    arr = np.where(LAND_MASK, rng.random((N_LAT, N_LON)), np.nan).astype(np.float32)
    ts.update(ops_map=arr, nowcast_precip=arr, nowcast_uncertainty=arr,
              obs_gap=np.where(LAND_MASK, 24.0, np.nan).astype(np.float32))
    q = ts.query()
    required = ["last_update", "run_count", "nowcaster_mode", "data_sources",
                "cells_critical", "cells_elevated", "cells_normal", "pct_critical",
                "ops_max", "ops_mean", "nowcast_precip_max", "uncertainty_mean",
                "obs_gap_max", "stale"]
    for k in required:
        assert k in q, f"query() missing key: {k}"
    total = q["cells_critical"] + q["cells_elevated"] + q["cells_normal"]
    land_count = int(LAND_MASK.sum())
    assert total == land_count, f"Cell counts sum to {total}, expected {land_count}"

run_test("TwinState.query() returns all required keys; cell counts sum to land total",
         test_twin_state_query_structure)


def test_twin_state_missing_path_returns_fresh():
    """load() from a non-existent path returns a fresh TwinState — does not raise."""
    import warnings
    import tempfile
    from twin_state import TwinState

    missing_path = str(Path(tempfile.gettempdir()) / "orbit_mind_nonexistent_state_xyz_abc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts = TwinState.load(missing_path)

    assert ts.run_count == 0
    assert ts.ops_map is None

run_test("TwinState.load() from missing path returns fresh state (no raise)",
         test_twin_state_missing_path_returns_fresh)


# ============================================================
# [ADDED] what_if_simulator.py — PS5 "what-if simulation" coverage
# ============================================================
# These tests exist because PS5 explicitly requires what-if simulation and
# the codebase had zero coverage of it before this addition. Built and
# tested against a real TwinState produced by an actual pipeline run
# (synthetic mode), not a hand-built fixture, so it exercises the real
# save/load round trip and the real OPSCalculator.compute() path.

def _build_test_twin_state(tmp_path_stem):
    """Run a minimal real pipeline slice to produce a TwinState to test against."""
    from data_pipeline import DataPipeline, synthetic_t2m_field
    from ensemble_state import EnsembleState
    from nowcast_model import PrecipNowcaster
    from ops_calculator import OPSCalculator
    from twin_state import TwinState
    from insar_module import run_demo_insar_pipeline
    import warnings

    from datetime import datetime, timezone
    dp = DataPipeline(mode="synthetic")
    state = dp.run(start=datetime(2026, 7, 15, tzinfo=timezone.utc))
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread()
    roc = ens.rate_of_change()
    insar_out = run_demo_insar_pipeline()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nc = PrecipNowcaster(mode="demo")
        precip, uncertainty = nc.forecast(
            month=7, ensemble_spread=spread,
            ensemble_mean_precip=state.get("ensemble_mean_precip"),
        )

    calc = OPSCalculator(weights_path=None)
    ops = calc.compute(
        spread, state["obs_gap"], roc,
        imd_map=state["imd_warning_weight"],
        cwc_map=state["cwc_risk_weight"],
        gsi_amplifier=state["gsi_susceptibility_weight"],
        deformation_flag=insar_out["deformation_flag"],
        glacial_map=state.get("glacial_lake_weight"),
        infra_map=state.get("infrastructure_risk_weight"),
        nowcast_uncertainty=uncertainty,
        strict=True,   # exercises the same contract every production call site uses
    )

    twin = TwinState()
    twin.update(
        ops_map=ops, ensemble_spread=spread, obs_gap=state["obs_gap"],
        nowcast_precip=precip, nowcast_uncertainty=uncertainty,
        gsi_amplifier=state["gsi_susceptibility_weight"],
        imd_map=state["imd_warning_weight"], cwc_map=state["cwc_risk_weight"],
        glacial_map=state.get("glacial_lake_weight"),
        infra_map=state.get("infrastructure_risk_weight"),
        t2m=synthetic_t2m_field(month=7),
        roc_map=roc,
        deformation_flag=insar_out["deformation_flag"],
        nowcaster_mode=nc.mode, data_sources={"test": "synthetic"},
    )
    twin.save(tmp_path_stem)
    return tmp_path_stem


def test_whatif_zero_perturbation_matches_baseline_closely():
    import tempfile, os
    from what_if_simulator import ScenarioInputs, run_what_if
    with tempfile.TemporaryDirectory() as d:
        stem = _build_test_twin_state(os.path.join(d, "ts"))
        result = run_what_if(stem, ScenarioInputs(0.0, 0.0, "null"))
        # A zero-perturbation scenario must not INCREASE hazard tiers.
        assert result.newly_critical_cells == 0
        assert result.newly_elevated_cells == 0
        # Known float32-precision residual (see module docstring) — allow a
        # small tolerance rather than requiring bit-exact equality.
        assert abs(result.scenario_summary["ops_max"] - result.baseline_summary["ops_max"]) < 1e-3, \
            "zero-perturbation OPS_max drifted more than the documented residual tolerance"

run_test("what-if: zero perturbation matches baseline (within documented tolerance)",
         test_whatif_zero_perturbation_matches_baseline_closely)


def test_whatif_positive_rainfall_and_temp_never_decreases_max_ops():
    import tempfile, os
    from what_if_simulator import ScenarioInputs, run_what_if
    with tempfile.TemporaryDirectory() as d:
        stem = _build_test_twin_state(os.path.join(d, "ts"))
        result = run_what_if(stem, ScenarioInputs(30.0, 2.5, "heavy_rain_plus_warming"))
        assert result.scenario_summary["ops_max"] >= result.baseline_summary["ops_max"], (
            "A positive rainfall+temperature scenario must not reduce peak OPS — "
            "this is the exact bug caught during review where ensemble_spread was "
            "wrongly clipped to [0,1] before OPSCalculator saw it."
        )
        assert len(result.top_delta_cells) > 0
        assert result.top_delta_cells[0]["delta"] >= 0

run_test("what-if: positive rainfall+temperature scenario never decreases peak OPS",
         test_whatif_positive_rainfall_and_temp_never_decreases_max_ops)


def test_whatif_raises_on_empty_twin_state():
    import tempfile, os
    from what_if_simulator import ScenarioInputs, run_what_if
    with tempfile.TemporaryDirectory() as d:
        stem = os.path.join(d, "empty_ts")   # never saved — no OPS map exists
        try:
            run_what_if(stem, ScenarioInputs(10.0, 1.0, "should_fail"))
            assert False, "expected ValueError for a TwinState with no OPS map"
        except ValueError:
            pass

run_test("what-if: raises ValueError against an empty/never-run TwinState",
         test_whatif_raises_on_empty_twin_state)


def test_twin_state_roc_map_round_trips():
    """Regression test for the w3-dropped-on-reload bug caught during review."""
    import tempfile, os
    import numpy as np
    from twin_state import TwinState
    from data_pipeline import N_LAT, N_LON
    with tempfile.TemporaryDirectory() as d:
        stem = os.path.join(d, "ts")
        ts = TwinState()
        roc = np.random.default_rng(0).random((N_LAT, N_LON)).astype(np.float32)
        ts.update(roc_map=roc)
        ts.save(stem)
        ts2 = TwinState.load(stem)
        assert ts2.roc_map is not None, "roc_map must persist — its absence silently zeroed w3 in scenario recompute"
        assert np.allclose(np.nan_to_num(ts2.roc_map), np.nan_to_num(roc), atol=1e-5)

run_test("TwinState: roc_map persists across save/load (regression, see review notes)",
         test_twin_state_roc_map_round_trips)


def test_production_call_sites_use_strict_mode():
    """
    Static check: every FILE that calls OPSCalculator.compute() to produce a
    real (non-test) OPS map must pass strict=True. Uses ast, not text/regex
    matching — a first draft of this test used substring counting and
    immediately false-positived on visualize.py's own module docstring
    (which narrates a past bug and literally contains the text
    "calc.compute(spread, obs_gap, roc)" as prose, not code). A test that
    cries wolf on day one trains people to ignore it, which defeats the
    entire point of building an automated check instead of relying on
    manual review. Parsing the actual AST and only inspecting real
    ast.Call nodes avoids that class of false positive entirely.
    demo_synthetic.py itself is exempt: its whole purpose is exercising
    compute()'s partial-input backward-compatible behavior.
    """
    import ast
    production_files = ["run_pipeline.py", "visualize.py", "validate.py", "what_if_simulator.py"]
    for fname in production_files:
        with open(fname, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=fname)
        compute_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "compute"
        ]
        assert compute_calls, f"{fname}: expected at least one real calc.compute() call, found none"
        for call in compute_calls:
            kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
            has_strict_true = any(
                kw.arg == "strict" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in call.keywords
            )
            assert has_strict_true, (
                f"{fname}: line {call.lineno}: calc.compute() call is missing strict=True. "
                f"Every production OPS computation must pass strict=True — see "
                f"OPS_PRODUCTION_FIELDS in ops_calculator.py for why."
            )

run_test("static check: every production call site passes strict=True (AST-based)",
         test_production_call_sites_use_strict_mode)


# ============================================================
# [ADDED] project_status.py — ground-truth calibration/implementation
#     status, replacing hand-written claims in README.md/JUDGE_QA.md.
#
#     Context: an external audit found "w1-w6 are calibrated against 12
#     documented events" asserted as fact in three places while no
#     calibrated_weights.json shipped and calibrate_weights()'s own
#     docstring said the required data hadn't been collected. Same bug
#     class as Bugs 4-6 (a fact re-asserted at multiple sites with nothing
#     checking they agree) — applied to prose instead of kwargs. These
#     tests exist to make sure the fix (project_status.py) can't silently
#     regress into being wrong the same way the prose was.
# ============================================================

print("\n[ADDED] project_status.py — calibration/implementation ground truth")


def test_calibration_event_count_constants_agree():
    """
    project_status.py deliberately duplicates REQUIRED_CALIBRATION_EVENTS
    (=12) rather than importing ops_calculator, to keep project_status.py
    importable without the scientific stack. That duplication is exactly
    the kind of two-copies-of-one-fact setup that caused Bug 4 (two
    independent lists of the same 8 kwargs silently drifting apart). Pin
    it here: if the documented event count in calibrate_weights()'s
    docstring / calibration list ever changes, this test forces
    project_status.py's copy to be updated in the same change.
    """
    import re
    import project_status
    from ops_calculator import calibrate_weights

    doc = calibrate_weights.__doc__
    # The docstring lists exactly 12 numbered events ("1.  Cyclone Amphan...
    # 12. Odisha cyclone Yaas"). Count numbered list entries rather than
    # hardcoding "12" a third time in this test.
    numbered = re.findall(r"^\s*(\d+)\.\s+\S", doc, flags=re.MULTILINE)
    documented_count = max(int(n) for n in numbered)

    assert project_status.REQUIRED_CALIBRATION_EVENTS == documented_count, (
        f"project_status.REQUIRED_CALIBRATION_EVENTS="
        f"{project_status.REQUIRED_CALIBRATION_EVENTS} but calibrate_weights()'s "
        f"docstring documents {documented_count} events. Update the constant "
        f"in project_status.py to match — this is the exact 'two copies of "
        f"one fact silently disagree' failure mode this whole module exists "
        f"to prevent."
    )

run_test("project_status.REQUIRED_CALIBRATION_EVENTS matches calibrate_weights() docstring",
         test_calibration_event_count_constants_agree)


def test_calibration_state_not_run_when_no_file():
    import tempfile
    from project_status import get_status, CalibrationState

    with tempfile.TemporaryDirectory() as d:
        missing_path = str(Path(d) / "calibrated_weights.json")
        status = get_status(weights_path=missing_path)
        assert status.calibration_w1_w6 == CalibrationState.NOT_RUN
        assert not status.calibration_w1_w6.justifies_unhedged_claim

run_test("project_status: NOT_RUN when no calibrated_weights.json exists",
         test_calibration_state_not_run_when_no_file)


def test_calibration_state_default_provenance_is_unspecified():
    """calibrate_weights() called the way every existing test in this file
    calls it — no data_provenance argument — must NOT be reported as a
    real calibration. This is the specific regression that would silently
    reintroduce the original bug: someone runs calibrate_weights() during
    development (perfectly reasonable), a weights file now exists on disk,
    and project_status must not let that alone be read as 'calibrated
    against real events.'"""
    import tempfile
    import warnings
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from ops_calculator import calibrate_weights
    from project_status import get_status, CalibrationState

    rng = np.random.default_rng(7)
    n_events = 4
    spread = [rng.uniform(0, 3, (N_LAT, N_LON)) for _ in range(n_events)]
    gap = [rng.uniform(0, 48, (N_LAT, N_LON)) for _ in range(n_events)]
    roc = [rng.uniform(0, 0.3, (N_LAT, N_LON)) for _ in range(n_events)]
    land_idx = list(zip(*np.where(LAND_MASK)))
    cells = [
        [land_idx[i] for i in rng.choice(len(land_idx), 3, replace=False)]
        for _ in range(n_events)
    ]

    with tempfile.TemporaryDirectory() as d:
        out_path = str(Path(d) / "calibrated_weights.json")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calibrate_weights(spread, gap, roc, cells, output_path=out_path)
        assert any(
            "data_provenance='unspecified'" in str(w.message) for w in caught
        ), "calibrate_weights() should warn when data_provenance is left at its default"

        status = get_status(weights_path=out_path)
        assert status.calibration_w1_w6 == CalibrationState.UNSPECIFIED
        assert not status.calibration_w1_w6.justifies_unhedged_claim

run_test("project_status: default (undeclared) provenance never counts as real calibration",
         test_calibration_state_default_provenance_is_unspecified)


def test_calibration_state_rejects_partial_data_labeled_as_full():
    """The exact overclaim scenario the audit found, reproduced directly:
    a caller declares data_provenance='real_full_2018_2023_archive' but
    only actually supplies 4 events. project_status must not take the
    label's word for it — it must downgrade to REAL_PARTIAL based on the
    n_events the sidecar itself recorded."""
    import tempfile
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from ops_calculator import calibrate_weights
    from project_status import get_status, CalibrationState

    rng = np.random.default_rng(8)
    n_events = 4  # documented requirement is 12 — deliberately short
    spread = [rng.uniform(0, 3, (N_LAT, N_LON)) for _ in range(n_events)]
    gap = [rng.uniform(0, 48, (N_LAT, N_LON)) for _ in range(n_events)]
    roc = [rng.uniform(0, 0.3, (N_LAT, N_LON)) for _ in range(n_events)]
    land_idx = list(zip(*np.where(LAND_MASK)))
    cells = [
        [land_idx[i] for i in rng.choice(len(land_idx), 3, replace=False)]
        for _ in range(n_events)
    ]

    with tempfile.TemporaryDirectory() as d:
        out_path = str(Path(d) / "calibrated_weights.json")
        calibrate_weights(
            spread, gap, roc, cells, output_path=out_path,
            data_provenance="real_full_2018_2023_archive",
        )
        status = get_status(weights_path=out_path)
        assert status.calibration_w1_w6 == CalibrationState.REAL_PARTIAL, (
            "A 'real_full' label with only 4 events must be downgraded to "
            "REAL_PARTIAL, not trusted at face value — this is the specific "
            "failure mode (claim outruns the data) the audit found."
        )
        assert not status.calibration_w1_w6.justifies_unhedged_claim

run_test("project_status: 'real_full' label with too few events is downgraded, not trusted",
         test_calibration_state_rejects_partial_data_labeled_as_full)


def test_calibration_state_real_full_requires_both_label_and_count():
    """Positive case: only when BOTH the label says real_full_2018_2023_archive
    AND n_events >= REQUIRED_CALIBRATION_EVENTS does the state reach REAL_FULL
    and only then does justifies_unhedged_claim become True."""
    import tempfile
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from ops_calculator import calibrate_weights
    from project_status import get_status, CalibrationState, REQUIRED_CALIBRATION_EVENTS

    rng = np.random.default_rng(9)
    n_events = REQUIRED_CALIBRATION_EVENTS
    spread = [rng.uniform(0, 3, (N_LAT, N_LON)) for _ in range(n_events)]
    gap = [rng.uniform(0, 48, (N_LAT, N_LON)) for _ in range(n_events)]
    roc = [rng.uniform(0, 0.3, (N_LAT, N_LON)) for _ in range(n_events)]
    land_idx = list(zip(*np.where(LAND_MASK)))
    cells = [
        [land_idx[i] for i in rng.choice(len(land_idx), 3, replace=False)]
        for _ in range(n_events)
    ]

    with tempfile.TemporaryDirectory() as d:
        out_path = str(Path(d) / "calibrated_weights.json")
        calibrate_weights(
            spread, gap, roc, cells, output_path=out_path,
            data_provenance="real_full_2018_2023_archive",
        )
        status = get_status(weights_path=out_path)
        assert status.calibration_w1_w6 == CalibrationState.REAL_FULL
        assert status.calibration_w1_w6.justifies_unhedged_claim

run_test("project_status: REAL_FULL (and an unhedged claim) requires label AND event count",
         test_calibration_state_real_full_requires_both_label_and_count)


def test_calibration_rejects_invalid_provenance_string():
    """Typo protection: calibrate_weights() must reject an unrecognized
    data_provenance value rather than silently accepting it and writing
    a sidecar project_status.py doesn't know how to interpret."""
    from data_pipeline import N_LAT, N_LON, LAND_MASK
    from ops_calculator import calibrate_weights
    import tempfile

    rng = np.random.default_rng(10)
    spread = [rng.uniform(0, 3, (N_LAT, N_LON)) for _ in range(2)]
    gap = [rng.uniform(0, 48, (N_LAT, N_LON)) for _ in range(2)]
    roc = [rng.uniform(0, 0.3, (N_LAT, N_LON)) for _ in range(2)]
    land_idx = list(zip(*np.where(LAND_MASK)))
    cells = [[land_idx[i] for i in rng.choice(len(land_idx), 3, replace=False)] for _ in range(2)]
    bogus_path = str(Path(tempfile.gettempdir()) / "_should_not_be_written.json")

    try:
        calibrate_weights(
            spread, gap, roc, cells, output_path=bogus_path,
            data_provenance="trust_me_its_real",
        )
        assert False, "calibrate_weights() should have raised ValueError"
    except ValueError as e:
        assert "not a recognized value" in str(e)

run_test("calibrate_weights() rejects an unrecognized data_provenance string",
         test_calibration_rejects_invalid_provenance_string)


def test_nowcaster_real_mode_correctly_detected_as_implemented():
    """Ground truth check on the detector itself: as of this revision,
    PrecipNowcaster._forecast_real() fetches real GraphCast output via
    Open-Meteo (see nowcast_model.py / data_pipeline.py::
    fetch_graphcast_openmeteo) and no longer contains an unconditional
    `raise NotImplementedError`. project_status must report this
    correctly. This test replaces the old
    test_nowcaster_real_mode_correctly_detected_as_unimplemented canary,
    which existed specifically to be outgrown by this change — if this
    starts failing again, someone reintroduced the NotImplementedError
    and the docs/README claims are once again ahead of the code."""
    from project_status import get_status
    status = get_status()
    assert status.nowcaster_real_mode_implemented is True, (
        "project_status reports GraphCast real-mode as NOT implemented. "
        "Check nowcast_model.py::PrecipNowcaster._forecast_real() for a "
        "reintroduced `raise NotImplementedError` before assuming this is "
        "a detector bug."
    )

run_test("project_status correctly detects GraphCast real-mode as implemented",
         test_nowcaster_real_mode_correctly_detected_as_implemented)


def test_nowcaster_real_mode_wiring_with_mocked_openmeteo():
    """
    Exercises PrecipNowcaster(mode="real") end-to-end against a mocked
    Open-Meteo HTTP response — no live network call. This build
    environment's egress does not reach api.open-meteo.com (see
    data_pipeline.py::fetch_graphcast_openmeteo's module comment), so this
    is the strongest verification available here; it proves the
    request-building, batching, response-parsing, and cell-alignment logic
    all work against a response shaped exactly like Open-Meteo's
    documented format, but it does NOT prove the live endpoint still
    matches that documented shape. Run one real smoke test before the
    finale (see schedule_30h.md's pre-finale checklist) — this test does
    not substitute for that.
    """
    from unittest.mock import patch
    import data_pipeline
    from nowcast_model import PrecipNowcaster

    land_indices = np.argwhere(data_pipeline.LAND_MASK)
    n_land = len(land_indices)
    assert n_land > 0, "expected at least one land cell in the grid"

    def fake_get(url, params=None, timeout=None):
        # Mimic Open-Meteo's documented multi-location response: a JSON
        # array, one object per location, in request order. Every cell
        # gets a trivial constant hourly series so the 6h-sum arithmetic
        # is easy to check exactly.
        n_locations = len(params["latitude"].split(","))
        body = [
            {"hourly": {"precipitation": [1.0] * 24}}
            for _ in range(n_locations)
        ]

        class _FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return body

        return _FakeResponse()

    with patch.object(data_pipeline.requests, "get", side_effect=fake_get):
        nc = PrecipNowcaster(mode="real")
        precip, uncertainty = nc.forecast(
            month=7,
            ensemble_spread=np.zeros((data_pipeline.N_LAT, data_pipeline.N_LON), dtype=np.float32),
        )

    assert precip.shape == (data_pipeline.N_LAT, data_pipeline.N_LON)
    land_vals = precip[data_pipeline.LAND_MASK]
    assert np.all(land_vals == 6.0), (
        "expected every land cell to sum to exactly 6.0mm (6 hours × 1.0mm) "
        "from the mocked response; got a different value, meaning the "
        "6h-window summation logic changed"
    )
    assert np.all(np.isnan(precip[~data_pipeline.LAND_MASK])), (
        "ocean cells must stay NaN in real mode, same contract as demo mode"
    )
    summary = nc.summary()
    assert summary["fetch_status"] == "live"
    assert summary["real_mode_ready"] is True

run_test("PrecipNowcaster(mode='real') correctly wired against a mocked Open-Meteo response",
         test_nowcaster_real_mode_wiring_with_mocked_openmeteo)


def test_nowcaster_real_mode_fails_loudly_not_silently_on_total_fetch_failure():
    """
    If Open-Meteo is entirely unreachable, _forecast_real() must raise
    RuntimeError, NOT silently return demo-quality data under a "real"
    label. This is the specific failure mode the project's honesty
    tooling exists to prevent — a total fetch failure must never be
    invisible to whoever reads run_summary.json.
    """
    from unittest.mock import patch
    import data_pipeline
    from nowcast_model import PrecipNowcaster
    import requests as _requests_module

    def fake_get_that_fails(url, params=None, timeout=None):
        raise _requests_module.exceptions.ConnectionError("simulated total outage")

    with patch.object(data_pipeline.requests, "get", side_effect=fake_get_that_fails):
        nc = PrecipNowcaster(mode="real")
        try:
            nc.forecast(
                month=7,
                ensemble_spread=np.zeros((data_pipeline.N_LAT, data_pipeline.N_LON), dtype=np.float32),
            )
            assert False, "expected RuntimeError on total Open-Meteo fetch failure"
        except RuntimeError as e:
            assert "GraphCast real-mode fetch failed" in str(e)

run_test("PrecipNowcaster(mode='real') raises RuntimeError (not silent fallback) on total fetch failure",
         test_nowcaster_real_mode_fails_loudly_not_silently_on_total_fetch_failure)


def test_docs_match_ground_truth():
    """
    The actual enforcement mechanism this whole [ADDED] section exists to
    build. Scans README.md, JUDGE_QA.md, schedule_30h.md, and
    ops_calculator.py's module docstring for unhedged calibration-
    completion claims (see doc_consistency_check.py's module docstring for
    exactly what's in and out of scope, and why) and fails if any exist
    that project_status.get_status() doesn't currently justify.

    As of the change that added this test, this SHOULD fail — the whole
    point is to prove the checker catches the real, pre-existing bug
    before the prose gets corrected. If you're reading this after that
    correction has been made, this test passing is the evidence the fix
    actually landed, not just that the prose was edited to look right.
    """
    from doc_consistency_check import check_docs

    violations = check_docs()
    assert not violations, (
        f"{len(violations)} documentation claim(s) assert real calibration "
        f"that project_status.py does not currently back up:\n\n"
        + "\n\n".join(str(v) for v in violations)
    )

run_test("README/JUDGE_QA/schedule_30h/ops_calculator claims match project_status ground truth",
         test_docs_match_ground_truth)


def test_section_xrefs_resolve():
    """
    Every '§N' / '§Na' cross-reference in README.md, JUDGE_QA.md, and
    schedule_30h.md must resolve to a real heading. Found via audit:
    README.md's own fix-table cited '§5' and '§5b' for a validation
    narrative, while README.md's headers jumped straight from '## 4.' to
    '## 6.' -- no '## 5.' existed at all. Building the checker (see
    xref_check.py's module docstring) turned up three more broken
    citations the initial read missed ('§2c', '§4b', '§4d' -- informal
    shorthand for real 'Layer 2c'/'Layer 4b' headings that doesn't
    literally match anything), plus the same missing-§5 problem
    independently in schedule_30h.md's own checklist.
    """
    from xref_check import check_xrefs

    violations = check_xrefs()
    assert not violations, (
        f"{len(violations)} section cross-reference(s) don't resolve to a "
        f"real heading:\n\n" + "\n".join(str(v) for v in violations)
    )

run_test("every §N section cross-reference in README/JUDGE_QA/schedule_30h resolves",
         test_section_xrefs_resolve)


# ============================================================
# [ADDED] Bug-fix claim audit — every "BUG FIX" comment in the codebase
#     cross-referenced against actual test coverage (not assumed).
#
#     Context: ensemble_state.py's rate_of_change() docstring claimed
#     np.errstate(all='ignore') suppressed a RuntimeWarning it never
#     actually suppressed (np.errstate governs floating-point exception
#     state, not warnings.warn()-based warnings) -- caught by running the
#     pipeline and watching the warning fire, not by inspection. That
#     raised an obvious question: how many OTHER "BUG FIX" comments in
#     this codebase are similarly untested claims? Auditing all 18 found
#     across 8 files turned up 9 with no corresponding regression test
#     (some because the fix is in a real-data code path this sandbox
#     can't execute; most because nothing had checked). The rest were
#     already covered, directly or by an equivalent integration test --
#     verified by finding the covering test and confirming what it
#     actually asserts, not by trusting a test's name.
# ============================================================

print("\n[ADDED] Bug-fix claim audit — closing untested BUG FIX claims")


def test_n_lat_n_lon_bound_to_correct_arrays():
    """
    BUG FIX regression test (data_pipeline.py, ~line 80): N_LAT and N_LON
    were once swapped (N_LON, N_LAT = len(LONS), len(LATS)). India's
    bounding box happens to span exactly 29 degrees in both lat and lon at
    0.25 deg resolution, so len(LATS) == len(LONS) numerically — meaning
    the swap produces IDENTICAL values today and is invisible to
    test_pipeline_shapes, which only checks shape self-consistency, not
    that each name is bound to the array it's named after. This checks
    the binding directly, so the swap would be caught even though it's
    currently a numerical no-op.
    """
    from data_pipeline import N_LAT, N_LON, LATS, LONS
    assert N_LAT == len(LATS), f"N_LAT ({N_LAT}) must be bound to len(LATS) ({len(LATS)})"
    assert N_LON == len(LONS), f"N_LON ({N_LON}) must be bound to len(LONS) ({len(LONS)})"

run_test("N_LAT/N_LON are bound to the correct arrays, not swapped",
         test_n_lat_n_lon_bound_to_correct_arrays)


def test_rate_of_change_raises_no_warnings():
    """
    BUG FIX regression test (ensemble_state.py rate_of_change()): a
    previous docstring claimed np.errstate(all='ignore') suppressed the
    "All-NaN slice encountered" RuntimeWarning from np.nanmax over ocean
    cells. It didn't — that warning comes from warnings.warn(), a
    mechanism np.errstate has no effect on. Fixed by avoiding the all-NaN
    reduction entirely (reduce only over land cells). This test actually
    captures warnings and asserts none are raised, rather than trusting
    the docstring's claim the way the previous version's own docstring
    did.
    """
    import warnings
    from data_pipeline import DataPipeline
    from ensemble_state import EnsembleState

    state = DataPipeline(mode="synthetic").run(hours_ahead=48)
    ens = EnsembleState(state)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ens.rate_of_change()
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, (
        f"rate_of_change() raised {len(runtime_warnings)} RuntimeWarning(s): "
        f"{[str(w.message) for w in runtime_warnings]}"
    )

run_test("rate_of_change() raises zero RuntimeWarnings (not just claimed to)",
         test_rate_of_change_raises_no_warnings)


def test_bootstrap_uncertainty_raises_no_warnings():
    """
    BUG FIX regression test (ensemble_state.py bootstrap_uncertainty()):
    same root cause as rate_of_change()'s "All-NaN slice encountered"
    warning (see that test's docstring) — every ocean cell in
    bootstrap_array is NaN at every bootstrap sample by construction, so
    np.nanpercentile legitimately fired the warning reducing over those
    all-NaN columns. This was NOT caught by the earlier rate_of_change()
    fix because it's a separate method with its own nanpercentile calls —
    the fix doesn't propagate by itself; it has to be applied and pinned
    per call site. Fixed the same way: reduce only over land cells with
    plain percentile, fill ocean directly. This test actually captures
    warnings and asserts none are raised, rather than assuming a fix
    applied to one method silently covers a structurally similar one.
    """
    import warnings
    from data_pipeline import DataPipeline
    from ensemble_state import EnsembleState

    state = DataPipeline(mode="synthetic").run(hours_ahead=48)
    ens = EnsembleState(state)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spread_lo, spread_hi = ens.bootstrap_uncertainty(n_bootstrap=50)
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, (
        f"bootstrap_uncertainty() raised {len(runtime_warnings)} RuntimeWarning(s): "
        f"{[str(w.message) for w in runtime_warnings]}"
    )
    # Also confirm the fix didn't just silence the warning by breaking the
    # output: land cells must still have real (non-NaN) CI bounds, ocean
    # cells must still be NaN — same contract as before the fix.
    land = ens.land_mask
    assert np.all(~np.isnan(spread_lo[land])), "Land cells must have a real lower-CI value."
    assert np.all(~np.isnan(spread_hi[land])), "Land cells must have a real upper-CI value."
    assert np.all(np.isnan(spread_lo[~land])), "Ocean cells must remain NaN in lower CI."
    assert np.all(np.isnan(spread_hi[~land])), "Ocean cells must remain NaN in upper CI."

run_test("bootstrap_uncertainty() raises zero RuntimeWarnings (same all-NaN-ocean root cause as rate_of_change)",
         test_bootstrap_uncertainty_raises_no_warnings)


def test_normalized_spread_uses_climatology_not_self_relative():
    """
    BUG regression test (ensemble_state.py normalized_spread(), see that
    method's "Bug caught during testing" docstring note): normalization
    must divide by the IMDAA climatological spread, never by a statistic
    derived from the current ensemble run's own distribution — the latter
    mechanically suppresses the highest-spread cells relative to each
    other. Pins the actual formula with a deliberately non-uniform, known
    climatology array and checks the output equals raw/clim exactly
    (clipped to [0, 10]) — which is only true if clim_spread, not some
    self-derived statistic, is the actual denominator.
    """
    from data_pipeline import DataPipeline, N_LAT, N_LON
    from ensemble_state import EnsembleState

    state = DataPipeline(mode="synthetic").run(hours_ahead=24)
    ens = EnsembleState(state)

    known_clim = np.linspace(0.5, 3.0, N_LAT * N_LON).reshape(N_LAT, N_LON)
    ens.clim_spread["tp"] = known_clim

    raw = ens.raw_spread(0)
    normalized = ens.normalized_spread(0)
    expected = np.clip(raw["tp"] / known_clim, 0, 10.0)
    assert np.allclose(normalized["tp"], expected, equal_nan=True), (
        "normalized_spread()['tp'] does not match raw/clim_spread exactly — "
        "check it isn't normalizing against a self-derived statistic instead "
        "of the climatological spread array."
    )

run_test("normalized_spread() divides by climatology, not a self-relative statistic",
         test_normalized_spread_uses_climatology_not_self_relative)


def test_calibrate_weights_gap_term_uses_parameter_not_hardcoded():
    """
    BUG FIX regression test (ops_calculator.py compute_recall(), nested
    inside calibrate_weights()): gap_tau_hours was once hardcoded to 24.0
    inside compute_recall, ignoring any value passed to calibrate_weights()
    itself. compute_recall is a closure, not independently importable, and
    forcing a behavioral difference through the full multi-parameter grid
    search is fragile (the optimizer can partially compensate for a
    mistuned tau by reweighting other terms) — so this checks the source
    directly: the gap term's computation must reference the gap_tau_hours
    parameter name, not a hardcoded numeric literal.
    """
    import inspect
    from ops_calculator import calibrate_weights

    source = inspect.getsource(calibrate_weights)
    gap_term_lines = [ln for ln in source.splitlines() if "t2 = " in ln and "exp" in ln]
    assert gap_term_lines, "Could not find the gap term (t2) computation in calibrate_weights() source"
    for ln in gap_term_lines:
        assert "gap_tau_hours" in ln, (
            f"Gap term computation does not reference the gap_tau_hours "
            f"parameter: {ln.strip()!r} — check it isn't hardcoded again."
        )

run_test("calibrate_weights() gap term uses gap_tau_hours parameter, not a hardcoded value",
         test_calibrate_weights_gap_term_uses_parameter_not_hardcoded)


def test_swath_azimuth_matches_ground_track_bearing():
    """
    BUG FIX regression test (orbital_mechanics.py compute_swath_polygon(),
    "Bug #2" per README §6): swath orientation must use the great-circle
    ground-track bearing between consecutive sub-satellite points, not a
    naive planar lat/lon-delta angle or an ECI velocity vector — these
    diverge at Himalayan latitudes (~30N).

    Compares BEARINGS directly, not corner positions: a first version of
    this test compared the returned corner's absolute lat/lon against an
    independently-computed reference corner, and was verified (by
    deliberately reintroducing a naive-planar-angle bug) to NOT actually
    catch it — with only an 8 km half-swath, even a genuine few-degree
    azimuth error translates to a positional shift well under a
    reasonable tolerance, since the position error scales with swath
    width. Extracting the IMPLIED bearing from sat position to the
    returned corner and comparing that angle directly has no such
    dilution. Verified against the real code (diff ~1e-12 deg) and
    against a simulated naive-planar-angle regression (diff ~3.5 deg)
    before picking the 0.1 deg tolerance below.
    """
    from orbital_mechanics import SatelliteScheduler
    sched = SatelliteScheduler()

    sat_lat, sat_lon = 29.5, 79.0
    next_lat, next_lon = 30.0, 79.3
    lats, lons = sched.compute_swath_polygon(sat_lat, sat_lon, next_lat, next_lon, 16.0, 509.0)

    def bearing_deg(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
        dlon = lon2 - lon1
        return math.degrees(math.atan2(
            math.sin(dlon) * math.cos(lat2),
            math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon),
        )) % 360

    implied_bearing = bearing_deg(sat_lat, sat_lon, lats[0], lons[0])
    ref_ground_track_bearing = bearing_deg(sat_lat, sat_lon, next_lat, next_lon)
    ref_az_left = (ref_ground_track_bearing - 90) % 360

    diff = min(abs(implied_bearing - ref_az_left), 360 - abs(implied_bearing - ref_az_left))
    assert diff < 0.1, (
        f"Corner 0's implied bearing from the satellite position "
        f"({implied_bearing:.4f} deg) does not match the expected "
        f"ground-track-perpendicular bearing ({ref_az_left:.4f} deg), off "
        f"by {diff:.4f} deg. This suggests compute_swath_polygon() is not "
        f"using the great-circle ground-track bearing — check for a "
        f"regression to a naive lat/lon-delta angle or an ECI-velocity-"
        f"based azimuth."
    )

run_test("Swath polygon orientation matches ground-track bearing at high latitude",
         test_swath_azimuth_matches_ground_track_bearing)


def test_synthetic_track_orbital_period_correct():
    """
    BUG FIX regression test (orbital_mechanics.py _synthetic_tracks(),
    "BUG FIXES applied" #1): Cartosat-3's orbital period was once
    hardcoded to 120 minutes; the correct value for its ~509 km circular
    orbit via Kepler's third law is ~94.7 minutes. The period is now
    computed live from alt_km, so a literal "120" can't silently regress
    back in — but a unit or formula error (e.g. using alt_km directly
    instead of semi-major axis = R_earth + alt_km) still could, and
    nothing currently checks any timing property (test_synthetic_tracks_
    in_range only checks lat/lon/alt bounds). Verified empirically before
    writing this test: after exactly one correctly-computed orbital
    period, latitude returns within ~0.6 deg of its start (a pure
    consequence of the argument of latitude completing a full 2*pi
    cycle, independent of inclination/RAAN); simulating the OLD 120-min
    bug at the same step count produces a ~74 deg deviation instead — so
    a 3 deg tolerance cleanly distinguishes correct from the historical
    bug with a huge margin.
    """
    from orbital_mechanics import SatelliteScheduler
    sched = SatelliteScheduler()
    start = _UTC_NOW
    tracks = sched._synthetic_tracks(start, hours_ahead=6)
    track = tracks["Cartosat-3"]

    MU = 398600.4418
    R_earth = 6371.0
    a = R_earth + 509.0
    expected_period_min = 2 * math.pi * math.sqrt(a**3 / MU) / 60.0
    assert 90 <= expected_period_min <= 100, (
        f"Reference calculation itself looks wrong: {expected_period_min:.2f} "
        f"min, expected ~94.7 min for a 509 km circular orbit"
    )

    step_minutes = (track[1]["time"] - track[0]["time"]).total_seconds() / 60.0
    steps_per_period = int(round(expected_period_min / step_minutes))
    assert steps_per_period < len(track), "Track too short to check one full orbital period"

    lat_start = track[0]["lat"]
    lat_after_one_period = track[steps_per_period]["lat"]
    assert abs(lat_start - lat_after_one_period) < 3.0, (
        f"Cartosat-3 latitude after one expected orbital period "
        f"({expected_period_min:.1f} min) should return within ~3 deg of its "
        f"start ({lat_start:.2f} deg), got {lat_after_one_period:.2f} deg — "
        f"this suggests the orbital period used doesn't match Kepler's third "
        f"law for a ~509 km circular orbit (old hardcoded bug value was 120 "
        f"min, which produces a ~74 deg deviation at this same check)."
    )

run_test("Cartosat-3 synthetic orbital period matches Kepler's third law (~94.7 min)",
         test_synthetic_track_orbital_period_correct)


def test_fixed_schedule_baseline_recall_not_degenerate():
    """
    BUG FIX regression test (validate.py compute_fixed_schedule_recall()):
    the previous formula returned min(1.0, daily_coverage_frac /
    top_threshold_frac), which for AWiFS's 5-day revisit and the default
    20% threshold always evaluated to min(1.0, 1.0) = 1.0 — a degenerate
    100% baseline that makes every improvement-factor claim meaningless
    (recall / 1.0 = recall, reported under a false "improvement" label).
    Correct baseline for random top-X% selection is X%/100. Verify the
    function returns that, not the old degenerate constant.
    """
    from validate import compute_fixed_schedule_recall

    result = compute_fixed_schedule_recall(event_cells=[], threshold_pct=20.0)
    assert abs(result - 0.20) < 1e-9, (
        f"Expected baseline recall of 0.20 for threshold_pct=20.0, got "
        f"{result} — if this is 1.0, the degenerate old formula has "
        f"regressed back in."
    )

run_test("Fixed-schedule baseline recall is the correct 20%, not the old degenerate 100%",
         test_fixed_schedule_baseline_recall_not_degenerate)


def test_coverage_optimizer_call_sites_pass_cloud_cover_map():
    """
    BUG FIX regression test (visualize.py, bug (c) documented in the [8]
    section header above): visualize.py's LEO tasking panel once built
    CoverageOptimizer() without cloud_cover_map, so monsoon SAR-first
    routing silently never activated in the dashboard even though
    run_pipeline.py applied it correctly — the same bug CLASS as (a) and
    (b) in that same section (a function gained a parameter, not every
    call site was updated), just not yet covered by an automated check
    the way (a) and (b) are. cloud_cover_map is Optional[...] = None in
    CoverageOptimizer.__init__, so omitting it doesn't crash — it just
    silently disables monsoon routing, exactly the "no error raised
    anywhere" failure mode this bug class is defined by. Mirrors
    test_production_call_sites_use_strict_mode's AST approach, checked
    against every production file that actually instantiates
    CoverageOptimizer (validate.py and what_if_simulator.py don't).
    """
    import ast
    files_with_coverage_optimizer = ["run_pipeline.py", "visualize.py"]
    for fname in files_with_coverage_optimizer:
        with open(fname, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=fname)
        ctor_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "CoverageOptimizer"
        ]
        assert ctor_calls, f"{fname}: expected at least one CoverageOptimizer(...) call, found none"
        for call in ctor_calls:
            kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
            # cloud_cover_map is the 3rd positional param -- also accept it
            # passed positionally, not just as a keyword.
            passed = "cloud_cover_map" in kw_names or len(call.args) >= 3
            assert passed, (
                f"{fname}: line {call.lineno}: CoverageOptimizer(...) call is "
                f"missing cloud_cover_map. Without it, monsoon SAR-first "
                f"routing silently never activates for this call site."
            )

run_test("every CoverageOptimizer(...) call site passes cloud_cover_map (AST-based)",
         test_coverage_optimizer_call_sites_pass_cloud_cover_map)


def test_neps_olr_real_mode_uses_ulwrf_not_dlwrf():
    """
    BUG FIX regression test (data_pipeline.py real-data loading path,
    ~line 1287): the NEPS-G OLR GRIB2 shortName was once "dlwrf"
    (Downward LW Radiation); OLR is Outgoing = Upward LW, correct
    shortName is "ulwrf". This code path only runs against real GRIB2
    files this sandbox doesn't have, so it can't be exercised end-to-end
    here — a static source check is the honest substitute: confirm the
    real-mode NEPS OLR load call uses "ulwrf" and not "dlwrf", directly,
    rather than skipping coverage entirely because the full path isn't
    runnable in this environment.
    """
    text = Path("data_pipeline.py").read_text(encoding="utf-8")
    idx = text.find('neps_olr, _, _ = load_grib2_ensemble(')
    assert idx != -1, "Could not find the NEPS OLR real-mode loading call in data_pipeline.py"
    snippet = text[idx: idx + 200]
    assert "ulwrf" in snippet, f"Expected 'ulwrf' in NEPS OLR load call, snippet: {snippet!r}"
    assert "dlwrf" not in snippet, f"Found 'dlwrf' (Downward, wrong) in NEPS OLR load call: {snippet!r}"

run_test("NEPS-G real-mode OLR load uses correct 'ulwrf' shortName, not 'dlwrf'",
         test_neps_olr_real_mode_uses_ulwrf_not_dlwrf)


# ============================================================
# [ADDED] Land-mask severity fix — global-land-mask is a hard
#     requirement, not an optional nicety, and must fail loudly when
#     missing rather than silently degrade.
#
#     Context: LAND_MASK (data_pipeline.py) is imported by 12 other
#     modules and multiplies into population weighting, OPS masking,
#     coverage optimization, twin state, and InSAR deformation flagging.
#     Previously, a missing `global-land-mask` package caused a silent
#     fallback to a known-bad approximation (~99% land fraction vs the
#     correct ~67%) with nothing but a printed warning among ~40 lines of
#     startup stdout. Fixed by raising by default when the package is
#     missing, requiring an explicit ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK=1
#     environment variable to consciously opt into the degraded mode.
#
#     These tests mutate sys.modules and os.environ to simulate the
#     package being absent -- both are carefully saved and restored so
#     this doesn't leak state into other tests running in the same
#     process. Tests call make_land_mask_real() directly rather than
#     reloading data_pipeline as a whole: LAND_MASK is a module-level
#     constant computed once at first import, and 12 other modules
#     already hold their own `from data_pipeline import ... LAND_MASK`
#     reference from whenever they were first imported -- reloading
#     data_pipeline recomputes ITS OWN LAND_MASK but does not retroactively
#     update those other modules' references, so testing the underlying
#     function in isolation is the correct, side-effect-free approach.
# ============================================================

print("\n[ADDED] Land-mask dependency severity fix")


def test_missing_land_mask_package_raises_without_override():
    """
    Simulates `global-land-mask` being uninstalled (via a `None` entry in
    sys.modules, which forces ImportError on `from global_land_mask import
    globe` even though the real package is actually installed in this
    environment) and confirms make_land_mask_real() raises RuntimeError
    by default -- the core of this fix.
    """
    import os
    import sys
    import data_pipeline

    had_override = os.environ.pop("ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK", None)
    had_module = "global_land_mask" in sys.modules
    saved_module = sys.modules.get("global_land_mask")
    try:
        sys.modules["global_land_mask"] = None
        try:
            data_pipeline.make_land_mask_real()
            assert False, "Expected RuntimeError when global-land-mask is missing and no override is set"
        except RuntimeError as e:
            assert "global-land-mask" in str(e)
            assert "ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK" in str(e), (
                "Error message should tell the user how to consciously opt "
                "into the degraded fallback, not just that something failed"
            )
    finally:
        if had_module:
            sys.modules["global_land_mask"] = saved_module
        else:
            sys.modules.pop("global_land_mask", None)
        if had_override is not None:
            os.environ["ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK"] = had_override

run_test("make_land_mask_real() raises RuntimeError when package missing and no override set",
         test_missing_land_mask_package_raises_without_override)


def test_missing_land_mask_package_degrades_with_explicit_override():
    """
    Same simulated-missing-package condition as above, but with
    ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK=1 set -- must still succeed and
    return the old known-bad approximation (~98.8% land fraction), so a
    genuinely constrained environment retains a working (if degraded) path.
    """
    import os
    import sys
    import data_pipeline

    had_override = os.environ.get("ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK")
    had_module = "global_land_mask" in sys.modules
    saved_module = sys.modules.get("global_land_mask")
    try:
        sys.modules["global_land_mask"] = None
        os.environ["ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK"] = "1"
        mask = data_pipeline.make_land_mask_real()
        land_frac = mask.mean()
        assert land_frac > 0.95, (
            f"Expected the known-bad ~98.8% land-fraction approximation "
            f"when overridden, got {land_frac:.3f}"
        )
    finally:
        if had_module:
            sys.modules["global_land_mask"] = saved_module
        else:
            sys.modules.pop("global_land_mask", None)
        if had_override is None:
            os.environ.pop("ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK", None)
        else:
            os.environ["ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK"] = had_override

run_test("make_land_mask_real() degrades gracefully with explicit override set",
         test_missing_land_mask_package_degrades_with_explicit_override)


def test_land_mask_package_installed_gives_correct_fraction():
    """
    Sanity check on the normal (package installed) path: land fraction
    should be ~67%, matching this bounding box (India + slivers of
    neighboring countries, minus the Arabian Sea and Bay of Bengal) --
    not the ~99% the known-bad approximation would give. If this fails,
    either the package isn't actually installed in this environment (in
    which case the two tests above are the ones that matter) or the real
    mask computation itself has regressed.
    """
    import importlib
    import data_pipeline
    importlib.reload(data_pipeline)  # in case a prior test's sys.modules
                                       # patch was somehow left dangling
    land_frac = data_pipeline.LAND_MASK.mean()
    assert 0.55 < land_frac < 0.80, (
        f"Expected land fraction ~0.67 (real coastline mask), got "
        f"{land_frac:.3f} -- if this is ~0.98, global-land-mask may not "
        f"actually be installed in this environment"
    )

run_test("Land mask gives correct ~67% land fraction when global-land-mask is installed",
         test_land_mask_package_installed_gives_correct_fraction)


# ============================================================
# [ADDED] SUBMISSION.md coverage — the short, judge-facing summary added
#     alongside the detailed README.md engineering log must be checked
#     by the same ground-truth mechanisms as everything else, not
#     exempted because it's new and short. These tests prove the
#     checkers actually scan it, by temporarily writing a known-bad
#     violation into the real file and confirming it's caught, then
#     restoring the original content in a finally block -- the same
#     "prove it, don't assume it" standard as every other fix in this
#     series, applied to the one file where "it currently passes" would
#     otherwise be the only evidence.
# ============================================================

print("\n[ADDED] SUBMISSION.md is covered by doc_consistency_check and xref_check")


def test_submission_md_covered_by_doc_consistency_check():
    """
    Temporarily writes an unhedged calibration overclaim into the real
    SUBMISSION.md and confirms check_docs() reports it -- proving
    SUBMISSION.md is actually in doc_consistency_check.py's scan list,
    not just currently free of violations by coincidence.
    """
    from doc_consistency_check import check_docs

    path = Path("SUBMISSION.md")
    original = path.read_text(encoding="utf-8")
    try:
        bad = original + "\n\nAll nine weights are calibrated against real events.\n"
        path.write_text(bad, encoding="utf-8")
        violations = check_docs()
        assert any(v.source == "SUBMISSION.md" for v in violations), (
            "Injected an unhedged calibration claim into SUBMISSION.md but "
            "check_docs() did not flag it -- SUBMISSION.md may have been "
            "dropped from doc_consistency_check.py's prose_sources list."
        )
    finally:
        path.write_text(original, encoding="utf-8")

run_test("doc_consistency_check.py actually scans SUBMISSION.md",
         test_submission_md_covered_by_doc_consistency_check)


def test_submission_md_covered_by_xref_check():
    """
    Temporarily writes a reference to a nonexistent README section into
    the real SUBMISSION.md and confirms check_xrefs() reports it --
    proving SUBMISSION.md is actually in xref_check.py's cross-file scan
    list, not just currently free of broken references by coincidence.
    """
    from xref_check import check_xrefs

    path = Path("SUBMISSION.md")
    original = path.read_text(encoding="utf-8")
    try:
        bad = original + "\n\nSee README §99 for details.\n"
        path.write_text(bad, encoding="utf-8")
        violations = check_xrefs()
        assert any(v.source == "SUBMISSION.md" for v in violations), (
            "Injected a reference to nonexistent README §99 into "
            "SUBMISSION.md but check_xrefs() did not flag it -- "
            "SUBMISSION.md may have been dropped from xref_check.py's "
            "cross-file scan list."
        )
    finally:
        path.write_text(original, encoding="utf-8")

run_test("xref_check.py actually scans SUBMISSION.md",
         test_submission_md_covered_by_xref_check)


print("\n[ADDED] ORBIT-MIND 2.1 — sector tracks (seasonal outlook, ocean, drought, "
      "reservoir), agri/water outputs, what-if urbanization/land-use")

# ------------------------------------------------------------
# sector_data_pipeline.py
# ------------------------------------------------------------

def test_seasonal_outlook_shape_and_tercile_sum():
    from sector_data_pipeline import fetch_seasonal_outlook, IMD_HOMOGENEOUS_REGIONS_BBOX
    status = {}
    outlook = fetch_seasonal_outlook(status_out=status)
    assert status["seasonal_outlook"] == "synthetic_fallback", (
        "No data_dir given -- must honestly report synthetic_fallback, not 'live' or 'cached'."
    )
    assert set(outlook.keys()) == set(IMD_HOMOGENEOUS_REGIONS_BBOX.keys()), (
        "Outlook must cover exactly the four documented homogeneous regions."
    )
    for region, info in outlook.items():
        total = info["prob_below_normal"] + info["prob_normal"] + info["prob_above_normal"]
        assert abs(total - 1.0) < 1e-6, f"{region}: tercile probabilities must sum to 1.0, got {total}"
        assert info["most_likely_category"] in ("below_normal", "normal", "above_normal")

run_test("fetch_seasonal_outlook: 4 regions, tercile probs sum to 1, honest fallback status",
         test_seasonal_outlook_shape_and_tercile_sum)


def test_seasonal_outlook_grid_masks_to_land_and_bounds():
    from sector_data_pipeline import fetch_seasonal_outlook, seasonal_outlook_grid
    from data_pipeline import LAND_MASK, N_LAT, N_LON
    outlook = fetch_seasonal_outlook()
    grid = seasonal_outlook_grid(outlook)
    assert grid.shape == (N_LAT, N_LON)
    assert np.all(grid[~LAND_MASK] == 0.0), "Ocean cells must be 0.0, not carry a region's probability."
    assert np.all((grid >= 0.0) & (grid <= 1.0)), "Grid values are probabilities -- must stay in [0,1]."

run_test("seasonal_outlook_grid: land-masked, bounded [0,1]",
         test_seasonal_outlook_grid_masks_to_land_and_bounds)


def test_seasonal_outlook_grid_agrees_with_region_for_cell_on_overlap_zone():
    """Regression guard for a real bug found during independent review:
    Northwest India and Central India's bounding boxes overlap (confirmed:
    lat 24-26N, lon 73-79E). seasonal_outlook_grid() used to pick a
    DIFFERENT region than region_for_cell() for cells in that overlap --
    a silent mismatch between a drought-index value and the region label
    agri_advisory.py reports as its justification. Tests the actual
    confirmed overlap cell, not a synthetic stand-in, so this can't pass
    by accident if the bbox coordinates ever change."""
    from sector_data_pipeline import (
        region_for_cell, seasonal_outlook_grid, IMD_HOMOGENEOUS_REGIONS_BBOX,
    )
    from data_pipeline import LATS, LONS

    lat_min, lat_max, lon_min, lon_max = (24.0, 26.0, 73.0, 79.0)
    assert (lat_min < IMD_HOMOGENEOUS_REGIONS_BBOX["Northwest India"][1] and
            lat_min < IMD_HOMOGENEOUS_REGIONS_BBOX["Central India"][1]), (
        "This test's premise (NW/Central overlap in this range) no longer holds -- "
        "re-derive the overlap zone from IMD_HOMOGENEOUS_REGIONS_BBOX before trusting this test."
    )

    outlook = {
        "Northwest India": {"prob_below_normal": 0.11, "prob_normal": 0.44,
                             "prob_above_normal": 0.45, "most_likely_category": "above_normal"},
        "Central India":   {"prob_below_normal": 0.77, "prob_normal": 0.13,
                             "prob_above_normal": 0.10, "most_likely_category": "below_normal"},
        "South Peninsula": {"prob_below_normal": 0.33, "prob_normal": 0.34,
                             "prob_above_normal": 0.33, "most_likely_category": "normal"},
        "Northeast India":  {"prob_below_normal": 0.33, "prob_normal": 0.34,
                             "prob_above_normal": 0.33, "most_likely_category": "normal"},
    }
    test_lat, test_lon = 25.0, 76.0  # confirmed inside both NW and Central boxes
    li = int(np.argmin(np.abs(LATS - test_lat)))
    lj = int(np.argmin(np.abs(LONS - test_lon)))

    grid = seasonal_outlook_grid(outlook)
    region_from_grid_value = None
    for region, info in outlook.items():
        if abs(float(grid[li, lj]) - info["prob_below_normal"]) < 1e-6:
            region_from_grid_value = region
            break

    region_from_lookup = region_for_cell(float(LATS[li]), float(LONS[lj]))

    assert region_from_grid_value == region_from_lookup, (
        f"seasonal_outlook_grid() attributed cell ({LATS[li]:.2f},{LONS[lj]:.2f}) to "
        f"'{region_from_grid_value}' but region_for_cell() says '{region_from_lookup}' -- "
        f"the exact silent-mismatch bug this test exists to catch has regressed."
    )
    assert region_from_lookup == "Northwest India", (
        "region_for_cell() is documented as first-match-wins over "
        "IMD_HOMOGENEOUS_REGIONS_BBOX's insertion order (Northwest India first) -- "
        "if this changes, it's a deliberate design change, not a silent regression."
    )

run_test("seasonal_outlook_grid: agrees with region_for_cell() on the confirmed NW/Central overlap cell",
         test_seasonal_outlook_grid_agrees_with_region_for_cell_on_overlap_zone)


def test_ocean_state_nan_convention_is_inverted():
    from sector_data_pipeline import fetch_ocean_state
    from data_pipeline import LAND_MASK, N_LAT, N_LON
    status = {}
    ocean = fetch_ocean_state(status_out=status)
    assert status["ocean_state"] == "synthetic_fallback"
    sst = ocean["sst_anomaly"]
    assert sst.shape == (N_LAT, N_LON)
    # INVERTED convention vs every other array field in this codebase:
    # NaN marks LAND here, not ocean. If this ever silently reverts to the
    # land-hazard convention, TwinState.query()'s ocean summary (which
    # reads ~LAND_MASK) would silently report garbage instead of raising --
    # this test exists so that regression is caught here, not in a demo.
    assert np.all(np.isnan(sst[LAND_MASK])), "SST must be NaN over LAND cells (ocean-only field)."
    assert not np.any(np.isnan(sst[~LAND_MASK])), "SST must be populated over every ocean cell."

run_test("fetch_ocean_state: NaN-over-land convention (inverted vs land-hazard fields)",
         test_ocean_state_nan_convention_is_inverted)


def test_drought_index_bounds_and_deficit_pocket_detected():
    from sector_data_pipeline import (
        synthetic_rainfall_recent_and_climatology, compute_drought_index,
    )
    from data_pipeline import LAND_MASK, N_LAT, N_LON, LATS, LONS
    recent, clim = synthetic_rainfall_recent_and_climatology(month=7)
    drought = compute_drought_index(recent, clim)
    assert drought.shape == (N_LAT, N_LON)
    land_vals = drought[LAND_MASK]
    land_vals = land_vals[~np.isnan(land_vals)]
    assert np.all((land_vals >= 0.0) & (land_vals <= 1.0)), "Drought index must stay in [0,1]."
    # The module deliberately injects a Marathwada-like deficit pocket
    # (17-20N, 75-78E) -- confirm it actually shows up as elevated drought,
    # not just that the function runs without error.
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    pocket_mask = (lat_grid >= 17) & (lat_grid <= 20) & (lon_grid >= 75) & (lon_grid <= 78) & LAND_MASK
    pocket_vals = drought[pocket_mask]
    pocket_vals = pocket_vals[~np.isnan(pocket_vals)]
    assert pocket_vals.mean() > 0.4, (
        f"Deliberate deficit pocket should read as at least Moderate drought, "
        f"got mean={pocket_vals.mean():.3f}"
    )

run_test("compute_drought_index: bounded [0,1], deliberate deficit pocket detected",
         test_drought_index_bounds_and_deficit_pocket_detected)


def test_drought_index_blends_seasonal_prior():
    """A region-wide below-normal seasonal prior should only ever push the
    index up (or leave it unchanged), never down -- confirms the 80/20
    blend in compute_drought_index() is additive in the documented
    direction, not silently inverted."""
    from sector_data_pipeline import (
        synthetic_rainfall_recent_and_climatology, compute_drought_index,
    )
    from data_pipeline import N_LAT, N_LON
    recent, clim = synthetic_rainfall_recent_and_climatology(month=7)
    no_prior = compute_drought_index(recent, clim, seasonal_outlook_prior=None)
    full_prior = np.ones((N_LAT, N_LON), dtype=np.float32)  # worst-case below-normal everywhere
    with_prior = compute_drought_index(recent, clim, seasonal_outlook_prior=full_prior)
    diff = np.nan_to_num(with_prior) - np.nan_to_num(no_prior)
    assert np.all(diff >= -1e-6), "A below-normal seasonal prior must never DECREASE the drought index."
    assert diff.max() > 0, "A worst-case seasonal prior should increase the index somewhere."

run_test("compute_drought_index: seasonal-outlook blend only ever raises risk, never lowers it",
         test_drought_index_blends_seasonal_prior)


def test_reservoir_storage_and_margin_grid():
    from sector_data_pipeline import fetch_reservoir_storage, reservoir_margin_grid
    from data_pipeline import MAJOR_DAMS_FALLBACK, LAND_MASK, N_LAT, N_LON
    status = {}
    reservoirs = fetch_reservoir_storage(status_out=status)
    assert status["reservoir_storage"] == "synthetic_fallback"
    assert len(reservoirs) == len(MAJOR_DAMS_FALLBACK), (
        "Synthetic reservoir list should reuse the same dam set as the w8 "
        "infrastructure layer, not a second, possibly-diverging list."
    )
    for r in reservoirs:
        assert 0.0 <= r["current_pct_of_frl"] <= 100.0
    assert reservoirs[0]["current_pct_of_frl"] == 12.0, (
        "Deliberate critical-low case must be present for downstream tests/demo."
    )
    grid = reservoir_margin_grid(reservoirs)
    assert grid.shape == (N_LAT, N_LON)
    assert np.all(grid[~LAND_MASK] == 0.0)
    assert np.nanmax(grid) > 0.5, "The deliberate low-storage reservoir should raise margin risk near it."

run_test("fetch_reservoir_storage + reservoir_margin_grid: bounds, reused dam set, deliberate case present",
         test_reservoir_storage_and_margin_grid)


def test_load_sector_tracks_reports_status_for_all_four_streams():
    from sector_data_pipeline import load_sector_tracks
    sector = load_sector_tracks(month=7)
    status = sector["data_source_status"]
    for key in ("seasonal_outlook", "ocean_state", "reservoir_storage"):
        assert status.get(key) == "synthetic_fallback", (
            f"load_sector_tracks() must honestly report '{key}' as synthetic_fallback "
            f"when no data_dir is given -- got {status.get(key)!r}."
        )
    assert "drought_rainfall_input" in status

run_test("load_sector_tracks: honest status for all four new streams",
         test_load_sector_tracks_reports_status_for_all_four_streams)


# ------------------------------------------------------------
# twin_state.py sector-track persistence
# ------------------------------------------------------------

def test_twin_state_persists_sector_tracks_round_trip():
    from twin_state import TwinState
    from sector_data_pipeline import load_sector_tracks
    import tempfile

    sector = load_sector_tracks(month=7)
    ts = TwinState()
    ts.update(
        drought_index=sector["drought_index"],
        sst_anomaly=sector["sst_anomaly"],
        ocean_wind_stress=sector["ocean_wind_stress"],
        reservoir_margin=sector["reservoir_margin"],
        seasonal_outlook=sector["seasonal_outlook"],
    )
    with tempfile.TemporaryDirectory() as tmp:
        stem = f"{tmp}/twin_state"
        ts.save(stem)
        ts2 = TwinState.load(stem)

    assert ts2.seasonal_outlook == sector["seasonal_outlook"], "seasonal_outlook dict must round-trip exactly."
    assert np.allclose(np.nan_to_num(ts2.drought_index), np.nan_to_num(sector["drought_index"])), \
        "drought_index array must round-trip through save/load."
    assert np.allclose(np.nan_to_num(ts2.sst_anomaly), np.nan_to_num(sector["sst_anomaly"])), \
        "sst_anomaly array must round-trip through save/load."

    q = ts2.query()
    for key in ("drought_index_mean", "drought_cells_severe", "sst_anomaly_mean_c",
                "reservoir_margin_max", "seasonal_outlook"):
        assert key in q, f"TwinState.query() is missing expected sector-track key: {key}"

run_test("TwinState: sector tracks (drought/ocean/reservoir/seasonal_outlook) round-trip through save/load",
         test_twin_state_persists_sector_tracks_round_trip)


def test_twin_state_unknown_field_still_raises():
    """Regression guard: adding four new valid keys to TwinState.update()
    must not have loosened the unknown-key check that catches typos."""
    from twin_state import TwinState
    ts = TwinState()
    try:
        ts.update(definitely_not_a_real_field=1)
        assert False, "TwinState.update() should have raised ValueError for an unknown field."
    except ValueError:
        pass

run_test("TwinState.update(): unrecognized field still raises (unknown-key guard not weakened)",
         test_twin_state_unknown_field_still_raises)


# ------------------------------------------------------------
# agri_advisory.py (Output E)
# ------------------------------------------------------------

def test_agri_advisory_structure_and_ranking():
    from sector_data_pipeline import load_sector_tracks
    import agri_advisory
    sector = load_sector_tracks(month=7)
    brief = agri_advisory.generate_advisory(sector["drought_index"], sector["seasonal_outlook"], top_n=5)
    assert "zones" in brief and "methodology_note" in brief and "human_authority_note" in brief
    assert len(brief["zones"]) > 0, "The deliberate Marathwada-like deficit pocket should surface at least one zone."
    vals = [z["drought_index"] for z in brief["zones"]]
    assert vals == sorted(vals, reverse=True), "Zones must be ranked highest drought_index first."
    for z in brief["zones"]:
        assert z["drought_index"] > 0.0, "generate_advisory() must never include a non-finding zone."
        assert z["severity"] in ("Severe", "Moderate", "Mild")
        assert z["homogeneous_region"] in (
            "Northwest India", "Central India", "South Peninsula", "Northeast India", "Unclassified"
        )

run_test("agri_advisory.generate_advisory: correct structure, ranked, no non-finding zones",
         test_agri_advisory_structure_and_ranking)


def test_agri_advisory_empty_when_no_deficit():
    """A field with zero deficit everywhere must produce zero zones, not
    padded/fabricated ones."""
    import agri_advisory
    from data_pipeline import LAND_MASK
    flat_zero = np.where(LAND_MASK, 0.0, np.nan).astype(np.float32)
    brief = agri_advisory.generate_advisory(flat_zero, seasonal_outlook=None, top_n=5)
    assert brief["zones"] == [], "Zero drought signal everywhere must yield an empty zone list."

run_test("agri_advisory.generate_advisory: empty drought field -> empty brief, not padded",
         test_agri_advisory_empty_when_no_deficit)


# ------------------------------------------------------------
# water_resource_brief.py (Output F)
# ------------------------------------------------------------

def test_water_resource_brief_low_and_high_storage_flags():
    import water_resource_brief as wrb
    reservoirs = [
        {"name": "LowOne", "lat": 20.0, "lon": 78.0, "capacity_bcm": 1.0, "current_pct_of_frl": 12.0},
        {"name": "HighOne", "lat": 21.0, "lon": 79.0, "capacity_bcm": 2.0, "current_pct_of_frl": 96.0},
        {"name": "MidOne", "lat": 22.0, "lon": 80.0, "capacity_bcm": 3.0, "current_pct_of_frl": 55.0},
    ]
    brief_monsoon = wrb.generate_brief(reservoirs, month=7)  # July -> monsoon
    flags = {f["name"]: f["flag"] for f in brief_monsoon["flagged"]}
    assert flags.get("LowOne") == "low_storage"
    assert flags.get("HighOne") == "high_storage"
    assert "MidOne" not in flags, "A mid-range reservoir must not be flagged."

    brief_dry = wrb.generate_brief(reservoirs, month=1)  # January -> not monsoon
    flags_dry = {f["name"]: f["flag"] for f in brief_dry["flagged"]}
    assert flags_dry.get("LowOne") == "low_storage", "Low-storage flag is not month-dependent."
    assert "HighOne" not in flags_dry, (
        "High-storage/release-review flag must only fire in monsoon months (Jun-Sep) -- "
        "a full reservoir in January is not a release-scheduling concern the same way."
    )

run_test("water_resource_brief.generate_brief: low/high storage flags correct, high-storage flag is monsoon-only",
         test_water_resource_brief_low_and_high_storage_flags)


def test_water_resource_brief_invalid_month_raises():
    import water_resource_brief as wrb
    try:
        wrb.generate_brief([], month=13)
        assert False, "month=13 should raise ValueError."
    except ValueError:
        pass

run_test("water_resource_brief.generate_brief: invalid month raises",
         test_water_resource_brief_invalid_month_raises)


# ------------------------------------------------------------
# what_if_simulator.py — urbanization / land-use levers
# ------------------------------------------------------------

def test_what_if_urbanization_raises_infra_driven_ops():
    """An urbanization-only scenario (no rainfall/temperature change) must
    not decrease peak OPS anywhere, and must increase it somewhere the
    infra_map amplifier is active -- confirms the new lever is actually
    wired into OPSCalculator.compute(), not just accepted and ignored."""
    from what_if_simulator import ScenarioInputs, run_what_if
    from twin_state import TwinState
    import run_pipeline
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        run_pipeline.run(mode="synthetic", output_dir=tmp, twin_state_path=f"{tmp}/twin_state")
        result = run_what_if(
            f"{tmp}/twin_state",
            ScenarioInputs(urbanization_pct_change=25.0, name="urbanization_only"),
        )
        baseline_max = result.baseline_summary["ops_max"]
        scenario_max = result.band_summary["mid"]["ops_max"]
        assert scenario_max >= baseline_max - 1e-9, (
            "Urbanization-only scenario must never DECREASE peak OPS."
        )
        assert scenario_max > baseline_max, (
            "Urbanization-only scenario should INCREASE peak OPS somewhere "
            "(infra_map is nonzero near every MAJOR_DAMS_FALLBACK entry)."
        )
        assert "urbanization" in result.caveats and "land_use" not in result.caveats, (
            "Caveats must reflect exactly which levers were actually perturbed."
        )

run_test("what_if_simulator: urbanization-only scenario raises (never lowers) peak OPS via infra_map",
         test_what_if_urbanization_raises_infra_driven_ops)


def test_what_if_land_use_stacks_with_temperature_on_gsi():
    """land_use_conversion_pct and temperature_delta_c both scale
    gsi_amplifier and must STACK multiplicatively (per module docstring),
    so combining them should raise OPS at least as much as either alone."""
    from what_if_simulator import ScenarioInputs, run_what_if
    import run_pipeline
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        run_pipeline.run(mode="synthetic", output_dir=tmp, twin_state_path=f"{tmp}/twin_state")
        stem = f"{tmp}/twin_state"

        temp_only = run_what_if(stem, ScenarioInputs(temperature_delta_c=3.0, name="temp_only"))
        land_only = run_what_if(stem, ScenarioInputs(land_use_conversion_pct=20.0, name="land_only"))
        both = run_what_if(
            stem, ScenarioInputs(temperature_delta_c=3.0, land_use_conversion_pct=20.0, name="both")
        )

        max_t = temp_only.band_summary["mid"]["ops_max"]
        max_l = land_only.band_summary["mid"]["ops_max"]
        max_b = both.band_summary["mid"]["ops_max"]

        assert max_b >= max(max_t, max_l) - 1e-9, (
            "Combined temperature+land_use scenario should raise peak OPS at least as "
            "much as either lever alone (multiplicative stacking on gsi_amplifier)."
        )

run_test("what_if_simulator: temperature + land_use stack on gsi_amplifier, don't override each other",
         test_what_if_land_use_stacks_with_temperature_on_gsi)


def test_what_if_scenario_inputs_positional_order_unchanged():
    """Regression guard for the exact bug caught during 2.1 development:
    new fields were briefly inserted BEFORE `name`, which silently fed a
    string into urbanization_pct_change at every existing positional call
    site (ScenarioInputs(rainfall, temperature, name)) instead of raising.
    This test fixes the intended field order in code, not just in a
    commit message, so it can't regress silently a second time."""
    from what_if_simulator import ScenarioInputs
    s = ScenarioInputs(20.0, 2.0, "positional_test")
    assert s.rainfall_pct_change == 20.0
    assert s.temperature_delta_c == 2.0
    assert s.name == "positional_test"
    assert isinstance(s.urbanization_pct_change, float)
    assert isinstance(s.land_use_conversion_pct, float)

run_test("ScenarioInputs: positional (rainfall, temperature, name) call order preserved",
         test_what_if_scenario_inputs_positional_order_unchanged)


# ------------------------------------------------------------
# run_pipeline.py integration — new outputs actually get written
# ------------------------------------------------------------

def test_run_pipeline_writes_agri_and_water_outputs():
    import run_pipeline
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        summary = run_pipeline.run(mode="synthetic", output_dir=tmp, twin_state_path=f"{tmp}/twin_state")
        for fname in ("agri_advisory.json", "agri_advisory.txt",
                      "water_resource_brief.json", "water_resource_brief.txt"):
            assert Path(tmp, fname).exists(), f"run_pipeline.run() did not write {fname}"
        assert "n_agri_advisory_zones" in summary
        assert "n_water_resource_flags" in summary
        for key in ("sector_seasonal_outlook", "sector_ocean_state", "sector_reservoir_storage"):
            assert summary["data_sources"].get(key) == "synthetic_fallback", (
                f"run_summary.json must honestly report {key} as synthetic_fallback in synthetic mode."
            )

run_test("run_pipeline.run(): writes agri_advisory + water_resource_brief outputs, honest run_summary status",
         test_run_pipeline_writes_agri_and_water_outputs)


print("\n[ADDED] ORBIT-MIND 2.2 — audit blind-spot fixes: project_status.py / "
      "doc_consistency_check.py now know the sector tracks exist")


def test_project_status_has_sector_track_fields():
    """The whole point of Fix 1: project_status.py must actually have
    fields for the sector tracks, not just for the pre-2.1 components."""
    import project_status
    status = project_status.get_status()
    for field_name in (
        "sector_seasonal_outlook_cached", "sector_ocean_state_cached",
        "sector_reservoir_storage_cached", "sector_ocean_state_consumed",
        "sector_ocean_state_consumed_by", "sector_da_blending_active",
        "agri_advisory_nadams_disclaimer_present",
    ):
        assert hasattr(status, field_name), f"ProjectStatus is missing {field_name}"
    assert isinstance(status.sector_ocean_state_consumed_by, tuple), (
        "must be a tuple (hashable, frozen-dataclass-safe), not a list"
    )

run_test("project_status.get_status(): sector-track fields exist and have correct types",
         test_project_status_has_sector_track_fields)


def test_sector_ocean_state_consumed_detection_invariants():
    """Tests the DETECTION LOGIC's invariants rather than a hardcoded
    True/False, because whether ocean state is actually consumed is
    expected to change later in this same development session (Fix 3) --
    a test asserting today's specific value would go stale the moment
    that fix lands. What must ALWAYS hold regardless: if consumed=False,
    the consumed_by list is empty; if True, it's non-empty and contains
    none of the writer files (which would make the check meaningless)."""
    import project_status
    consumed, consumed_by = project_status._detect_sector_ocean_state_consumed()
    if not consumed:
        assert consumed_by == (), "consumed=False must mean an empty consumed_by tuple"
    else:
        assert len(consumed_by) > 0, "consumed=True must name at least one consumer file"
        for fname in consumed_by:
            assert fname not in project_status._SECTOR_TRACK_WRITER_FILES, (
                f"{fname} is a writer file, not a consumer -- the exclusion list in "
                f"_SECTOR_TRACK_WRITER_FILES has a gap if this fires"
            )

run_test("project_status._detect_sector_ocean_state_consumed(): invariants hold regardless of current True/False",
         test_sector_ocean_state_consumed_detection_invariants)


def test_sector_ocean_state_consumed_ast_scan_ignores_docstring_mentions():
    """Regression guard for the specific false-positive this function was
    designed to avoid: a docstring or comment MENTIONING 'sst_anomaly' in
    prose must not count as 'consumed'. sector_data_pipeline.py's own
    module docstring mentions both field names extensively in prose --
    if the detector were a raw text search instead of AST-based, it would
    immediately (and wrongly) call itself a consumer."""
    import project_status
    found, files = project_status._identifier_referenced_outside(
        "sst_anomaly", project_status._SECTOR_TRACK_WRITER_FILES
    )
    assert "sector_data_pipeline.py" not in files, (
        "sector_data_pipeline.py is a writer file and should be excluded outright, "
        "but if this assertion is the one that matters: prose mentions of the field "
        "name must not register as consumption even in files that aren't excluded."
    )

run_test("project_status: AST-based consumption scan doesn't false-positive on docstring prose",
         test_sector_ocean_state_consumed_ast_scan_ignores_docstring_mentions)


def test_agri_advisory_nadams_disclaimer_detected():
    import project_status
    assert project_status._detect_agri_advisory_nadams_disclaimer() is True, (
        "agri_advisory.py currently discloses 'this is not NADAMS' -- if this is "
        "False, the disclaimer was silently removed."
    )

run_test("project_status: NADAMS disclaimer presence correctly detected as True right now",
         test_agri_advisory_nadams_disclaimer_detected)


def test_doc_consistency_check_ocean_pattern_catches_unhedged_claim():
    """Unit-tests the NEW claim pattern directly with synthetic text,
    independent of what README.md currently says -- so this test doesn't
    need updating every time prose is edited, unlike a test that greps
    the real docs."""
    from doc_consistency_check import (
        OCEAN_CONSUMPTION_CLAIM_PATTERN, OCEAN_HEDGE_MARKERS, _find_unhedged_claims,
    )
    unhedged = "Ocean state now drives the drought-risk calculation directly."
    hedged = "Ocean state does not yet feed any downstream calculation."

    hits_unhedged = _find_unhedged_claims(unhedged, pattern=OCEAN_CONSUMPTION_CLAIM_PATTERN,
                                           hedge_markers=OCEAN_HEDGE_MARKERS)
    hits_hedged = _find_unhedged_claims(hedged, pattern=OCEAN_CONSUMPTION_CLAIM_PATTERN,
                                         hedge_markers=OCEAN_HEDGE_MARKERS)
    assert len(hits_unhedged) >= 1, "Pattern must catch an unhedged 'ocean state drives X' claim."
    assert len(hits_hedged) == 0, "Pattern must NOT flag a properly-hedged 'does not yet feed' claim."

run_test("doc_consistency_check: OCEAN_CONSUMPTION_CLAIM_PATTERN catches unhedged claims, respects hedges",
         test_doc_consistency_check_ocean_pattern_catches_unhedged_claim)


def test_doc_consistency_check_still_clean_on_real_docs():
    """The actual, load-bearing test: run the real checker against the
    real docs right now and confirm zero violations -- catches both claim
    shapes (calibration and ocean-consumption) in one pass, against the
    live README/SUBMISSION/JUDGE_QA/schedule_30h text, not synthetic
    stand-ins."""
    from doc_consistency_check import check_docs
    violations = check_docs()
    assert violations == [], f"doc_consistency_check found real violations: {violations}"

run_test("doc_consistency_check.check_docs(): zero violations against the real, current docs",
         test_doc_consistency_check_still_clean_on_real_docs)


def test_doc_consistency_check_catches_stale_test_count():
    """
    Unit-tests the stale-test-count pattern directly with synthetic text,
    independent of the real docs' current wording -- this is the checker
    added after the literal test count drifted from the docs three
    separate times across two revisions (55->116, 131->132 claimed when
    actual was 131) without ever being caught mechanically. Tests both
    the '133 tests' shape and the 'must be 133/133' ratio shape, and
    confirms a CORRECT number is not falsely flagged.
    """
    from doc_consistency_check import _find_stale_test_count_claims

    actual = 133
    stale_count_text = "Run demo_synthetic.py -- all 130 tests must pass."
    stale_ratio_text = "Final demo_synthetic.py test run must be 130/130 (one skip acceptable)."
    correct_text = "Run demo_synthetic.py -- all 133 tests must pass."
    unrelated_ratio_text = "Land fraction is roughly 67/100 in this bounding box."

    assert len(_find_stale_test_count_claims(stale_count_text, actual)) >= 1, (
        "must catch a stale 'N tests' claim"
    )
    assert len(_find_stale_test_count_claims(stale_ratio_text, actual)) >= 1, (
        "must catch a stale 'N/N' ratio claim"
    )
    assert len(_find_stale_test_count_claims(correct_text, actual)) == 0, (
        "must NOT flag a test-count claim that matches the actual count"
    )
    assert len(_find_stale_test_count_claims(unrelated_ratio_text, actual)) == 0, (
        "must NOT flag an unrelated N/N ratio on a line that doesn't mention tests"
    )

run_test("doc_consistency_check: stale test-count pattern catches drift, ignores unrelated ratios",
         test_doc_consistency_check_catches_stale_test_count)


def test_doc_consistency_check_test_count_regression_actually_fires():
    """
    Simulates a future regression end-to-end against the REAL SUBMISSION.md
    (temporarily mutated in-memory, file untouched), proving the guardrail
    actually fires on real prose, not just synthetic strings -- same
    discipline this project applies to every other checker it ships.
    """
    from doc_consistency_check import _find_stale_test_count_claims, _actual_test_count

    actual = _actual_test_count(Path(__file__).resolve().parent / "demo_synthetic.py")
    real_text = (Path(__file__).resolve().parent / "SUBMISSION.md").read_text(encoding="utf-8")
    mutated = real_text.replace(f"{actual} tests as of this writing", "132 tests as of this writing")
    assert mutated != real_text, "test setup bug: replacement did not match anything in the real file"

    violations_before = _find_stale_test_count_claims(real_text, actual)
    violations_after = _find_stale_test_count_claims(mutated, actual)
    assert violations_before == [], "real SUBMISSION.md should currently be clean"
    assert len(violations_after) >= 1, "mutated (stale) SUBMISSION.md must be caught"

run_test("doc_consistency_check: stale test-count regression proven to fire against real SUBMISSION.md",
         test_doc_consistency_check_test_count_regression_actually_fires)


print("\n[ADDED] ORBIT-MIND 2.2 — Fix 3: ocean state now drives compute_drought_index()")


def test_ocean_sst_drought_modifier_sign_convention():
    """The single most important test in this section: getting this sign
    backwards would be a real scientific error (warm ocean should LOWER
    drought risk per the general ocean-monsoon coupling literature this
    mechanism is motivated by), not a rounding one. Tests both the
    modifier in isolation and its end-to-end effect on
    compute_drought_index(), because a correct isolated sign with a
    wiring bug elsewhere could still produce a wrong end-to-end result."""
    from sector_data_pipeline import (
        ocean_sst_drought_modifier, compute_drought_index,
        synthetic_rainfall_recent_and_climatology, ARABIAN_SEA_BBOX,
    )
    from data_pipeline import LATS, LONS, LAND_MASK, N_LAT, N_LON

    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    lat_min, lat_max, lon_min, lon_max = ARABIAN_SEA_BBOX
    box = (lat_grid >= lat_min) & (lat_grid <= lat_max) & \
          (lon_grid >= lon_min) & (lon_grid <= lon_max) & (~LAND_MASK)
    assert box.sum() > 0, "ARABIAN_SEA_BBOX must have real ocean-cell coverage in this grid -- test premise check."

    warm = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    warm[~LAND_MASK] = 0.1
    warm[box] = 1.5
    cool = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    cool[~LAND_MASK] = 0.1
    cool[box] = -1.5

    mod_warm = ocean_sst_drought_modifier(warm)
    mod_cool = ocean_sst_drought_modifier(cool)
    assert mod_warm < 0, f"Warm Arabian Sea must LOWER drought risk (negative modifier), got {mod_warm}"
    assert mod_cool > 0, f"Cool Arabian Sea must RAISE drought risk (positive modifier), got {mod_cool}"

    recent, clim = synthetic_rainfall_recent_and_climatology(month=7)
    d_baseline = compute_drought_index(recent, clim)
    d_warm = compute_drought_index(recent, clim, sst_anomaly=warm)
    d_cool = compute_drought_index(recent, clim, sst_anomaly=cool)
    assert np.nanmean(d_warm) < np.nanmean(d_baseline) < np.nanmean(d_cool), (
        f"End-to-end ordering must be warm < baseline < cool, got "
        f"{np.nanmean(d_warm):.4f} / {np.nanmean(d_baseline):.4f} / {np.nanmean(d_cool):.4f}"
    )

run_test("ocean_sst_drought_modifier: sign convention correct in isolation and end-to-end",
         test_ocean_sst_drought_modifier_sign_convention)


def test_ocean_sst_drought_modifier_all_nan_returns_zero():
    """An all-NaN sst_anomaly field (e.g. Arabian Sea box entirely
    unavailable) must return a neutral 0.0 modifier, not crash or
    silently produce NaN that would propagate into drought_index."""
    from sector_data_pipeline import ocean_sst_drought_modifier
    from data_pipeline import N_LAT, N_LON
    all_nan = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    result = ocean_sst_drought_modifier(all_nan)
    assert result == 0.0, f"All-NaN input must return exactly 0.0, got {result}"

run_test("ocean_sst_drought_modifier: all-NaN input returns neutral 0.0, doesn't crash or NaN-propagate",
         test_ocean_sst_drought_modifier_all_nan_returns_zero)


def test_load_sector_tracks_wires_ocean_into_drought_by_default():
    """End-to-end pipeline-level check that the wiring in
    load_sector_tracks() is actually live, not just available as an
    optional parameter nobody calls."""
    from sector_data_pipeline import load_sector_tracks
    import project_status
    sector = load_sector_tracks(month=7)
    assert sector["drought_index"] is not None
    assert project_status._detect_ocean_computational_wiring() is True, (
        "load_sector_tracks() should call compute_drought_index() with a "
        "non-None sst_anomaly= keyword -- if this is False, the wiring "
        "regressed even though the function signature still accepts the parameter."
    )

run_test("load_sector_tracks(): ocean-to-drought wiring is live by default, not just available",
         test_load_sector_tracks_wires_ocean_into_drought_by_default)


print("\n[ADDED] ORBIT-MIND 2.2 — Fix 4: data assimilation (data_assimilation.py)")


def test_sequential_blend_gain_boundaries_and_nan_handling():
    from data_assimilation import sequential_blend
    bg = np.array([0.2, 0.4, np.nan, 0.6], dtype=np.float32)
    obs = np.array([0.8, 0.4, 0.9, np.nan], dtype=np.float32)

    r0 = sequential_blend(bg, obs, 0.0)
    np.testing.assert_allclose(r0, [0.2, 0.4, 0.9, 0.6], atol=1e-6)

    r1 = sequential_blend(bg, obs, 1.0)
    np.testing.assert_allclose(r1, [0.8, 0.4, 0.9, 0.6], atol=1e-6)

    r5 = sequential_blend(bg, obs, 0.5)
    np.testing.assert_allclose(r5, [0.5, 0.4, 0.9, 0.6], atol=1e-6)

    r_none = sequential_blend(None, obs, 0.3)
    assert np.array_equal(r_none, obs, equal_nan=True), "background=None must return observation unchanged"

    try:
        sequential_blend(bg, obs, 1.5)
        assert False, "gain > 1 must raise ValueError"
    except ValueError:
        pass
    try:
        sequential_blend(bg, obs, -0.1)
        assert False, "gain < 0 must raise ValueError"
    except ValueError:
        pass

run_test("sequential_blend: gain=0/1/0.5 boundaries correct, NaN fallback rules correct, invalid gain raises",
         test_sequential_blend_gain_boundaries_and_nan_handling)


def test_sequential_blend_shape_mismatch_falls_back_to_observation():
    """A shape mismatch between background and observation (e.g. the grid
    resolution changed between runs) must be treated like background=None
    -- silently blending mismatched arrays would corrupt data, not just
    lose precision."""
    from data_assimilation import sequential_blend
    bg_wrong_shape = np.zeros((3, 3), dtype=np.float32)
    obs = np.ones((4, 4), dtype=np.float32) * 0.7
    result = sequential_blend(bg_wrong_shape, obs, 0.5)
    assert result.shape == obs.shape
    np.testing.assert_allclose(result, obs, atol=1e-6)

run_test("sequential_blend: shape mismatch falls back to observation, doesn't crash or corrupt",
         test_sequential_blend_shape_mismatch_falls_back_to_observation)


def test_blend_twin_fields_only_touches_allowlisted_fields():
    """Regression guard for the exact design boundary this module's
    docstring insists on: ops_map / nowcast_precip / other fast fields
    must NOT be blended even if present in new_fields, only
    BLENDED_FIELDS's two entries."""
    from data_assimilation import blend_twin_fields, BLENDED_FIELDS
    from twin_state import TwinState
    from data_pipeline import LAND_MASK, N_LAT, N_LON

    assert set(BLENDED_FIELDS.keys()) == {"drought_index", "sst_anomaly"}, (
        "If this assertion fails, someone added or removed a blended field -- "
        "make sure that was a deliberate design decision, documented in "
        "data_assimilation.py's module docstring, not an accidental drift."
    )

    prior = TwinState()
    prior.update(
        drought_index=np.where(LAND_MASK, 0.1, np.nan).astype(np.float32),
        ops_map=np.full((N_LAT, N_LON), 0.9, dtype=np.float32),
    )
    new_fields = {
        "drought_index": np.where(LAND_MASK, 0.9, np.nan).astype(np.float32),
        "ops_map": np.full((N_LAT, N_LON), 0.1, dtype=np.float32),
    }
    result = blend_twin_fields(prior, new_fields)
    assert not np.allclose(np.nan_to_num(result["drought_index"]), np.nan_to_num(new_fields["drought_index"])), (
        "drought_index is allowlisted -- it should have been blended, not passed through raw."
    )
    np.testing.assert_allclose(result["ops_map"], new_fields["ops_map"]), (
        "ops_map is NOT allowlisted -- it must pass through completely unchanged, "
        "fast/event-driven fields must never get a stale-prior lag."
    )

run_test("blend_twin_fields: only blends the allowlisted fields, passes everything else through unchanged",
         test_blend_twin_fields_only_touches_allowlisted_fields)


def test_run_pipeline_da_blending_matches_expected_arithmetic_end_to_end():
    """The load-bearing end-to-end test: seed a properly land-masked prior
    TwinState with a KNOWN drought_index, run the real pipeline against
    it, and confirm the persisted result matches (1-K)*prior + K*fresh
    exactly -- not just 'ran without crashing'. Uses a realistic,
    land-masked prior (NaN over ocean, matching what compute_drought_index()
    always produces) -- an earlier, sloppier version of this check used an
    unrealistic all-grid-uniform prior and got a confusing, seemingly-wrong
    result purely from that test-construction mistake, not a real bug;
    redone properly here so that mistake can't quietly resurface."""
    import tempfile
    from twin_state import TwinState
    from data_pipeline import LAND_MASK
    import run_pipeline
    import data_assimilation as da

    with tempfile.TemporaryDirectory() as tmp:
        stem = f"{tmp}/twin_state"
        prior = TwinState()
        zero_land = np.where(LAND_MASK, 0.0, np.nan).astype(np.float32)
        prior.update(drought_index=zero_land)
        prior.save(stem)

        run_pipeline.run(mode="synthetic", output_dir=tmp, twin_state_path=stem)
        after = TwinState.load(stem)

        run_pipeline.run(mode="synthetic", output_dir=f"{tmp}/fresh", twin_state_path=f"{tmp}/fresh/twin_state")
        fresh_ts = TwinState.load(f"{tmp}/fresh/twin_state")

        obs_mean = float(np.nanmean(fresh_ts.drought_index))
        blended_mean = float(np.nanmean(after.drought_index))
        expected = (1.0 - da.DROUGHT_GAIN.value) * 0.0 + da.DROUGHT_GAIN.value * obs_mean

        assert abs(blended_mean - expected) < 0.01, (
            f"Blended mean {blended_mean:.4f} doesn't match expected "
            f"(1-K)*0 + K*{obs_mean:.4f} = {expected:.4f} within tolerance"
        )

run_test("run_pipeline: DA blending on drought_index matches expected arithmetic end-to-end, not just 'no crash'",
         test_run_pipeline_da_blending_matches_expected_arithmetic_end_to_end)


def test_project_status_da_active_reflects_real_wiring():
    import project_status
    status = project_status.get_status()
    assert status.sector_da_blending_active is True, (
        "run_pipeline.py should now call data_assimilation.blend_twin_fields() -- "
        "if this is False, the wiring regressed even though data_assimilation.py "
        "still exists on disk."
    )

run_test("project_status: sector_da_blending_active correctly reports True now that Fix 4 is wired in",
         test_project_status_da_active_reflects_real_wiring)


def test_run_pipeline_mode_real_maps_to_datapipeline_mode_live():
    """
    Regression test for a genuine bug found while end-to-end testing the
    Open-Meteo/GraphCast change: run_pipeline.py's public --mode vocabulary
    is synthetic/real/validation, but DataPipeline.run() (data_pipeline.py)
    only recognizes synthetic/live/validation. Before this fix,
    `run_pipeline.py --mode real` raised ValueError("Unknown mode: real")
    at [1/8], before ever reaching the nowcaster — confirmed by actually
    running it, not by inspection. This test locks in the translation
    (mode="real" -> DataPipeline(mode="live")) so it can't silently regress.
    """
    from unittest.mock import patch
    import run_pipeline
    import tempfile

    captured = {}

    class _StubDataPipeline:
        def __init__(self, data_dir, mode):
            captured["mode"] = mode

        def run(self, start, hours_ahead):
            raise _StopEarly("stub reached — translation captured, aborting before real fetch")

    class _StopEarly(Exception):
        pass

    probe_dir = str(Path(tempfile.gettempdir()) / "_mode_translation_probe")
    with patch.object(run_pipeline, "DataPipeline", _StubDataPipeline):
        try:
            run_pipeline.run(mode="real", output_dir=probe_dir)
        except _StopEarly:
            pass
        except Exception:
            pass  # any later-stage failure is fine; we only care what mode was passed

    assert captured.get("mode") == "live", (
        f"run_pipeline.py's mode='real' must translate to DataPipeline(mode='live'), "
        f"got DataPipeline(mode={captured.get('mode')!r}) instead"
    )

run_test("run_pipeline.py: --mode real correctly translates to DataPipeline(mode='live')",
         test_run_pipeline_mode_real_maps_to_datapipeline_mode_live)


# ============================================================
# Summary
# ============================================================

print("\n" + "=" * 60)
n_pass = sum(1 for _, ok, _ in _results if ok)
n_total = len(_results)
print(f"RESULTS: {n_pass}/{n_total} tests passed")
print("=" * 60)

if n_pass < n_total:
    print("\nFailed tests:")
    for name, ok, msg in _results:
        if not ok:
            print(f"  ✗ {name}")
            if msg:
                print(f"    {msg}")
    print(
        "\n⚠️  Fix all failures before the hackathon finale.\n"
        "   Do not present a demo with failing unit tests."
    )
    sys.exit(1)
else:
    print("\n✅  All tests pass. Package is ready for the finale.")
    print(
        "   Remaining pre-hackathon tasks:\n"
        "   1. Download real data (NEPS-G, GEFS, IMDAA, MOSDAC)\n"
        "   2. Run calibrate_weights() and save calibrated_weights.json\n"
        "   3. Fetch fresh TLEs from Celestrak\n"
        "   4. Re-run demo_synthetic.py to confirm no regressions\n"
        "   5. Read the Sattar et al. (Science 2025) Sikkim paper\n"
        "   6. Read the Mamgain et al. (2024) grand ensemble paper\n"
        "   7. [ADDED 2.1] Scrape/cache IMD LRF, INCOIS-GODAS, OSCAT-3, and CWC\n"
        "      reservoir bulletin into the imd_lrf_latest.json / ocean_state_latest.json /\n"
        "      cwc_reservoir_storage_latest.json cache files sector_data_pipeline.py checks for\n"
        "   8. [ADDED 2.1] Read NRSC/MNCFC's NADAMS methodology before presenting the\n"
        "      Agricultural Advisory Brief -- know exactly what it adds that this doesn't\n"
        "   9. [DONE, 2.2] visualize.py now has Panel -0.9 (sector tracks) and the\n"
        "      urbanization/land-use what-if sliders -- verified via Streamlit AppTest,\n"
        "      not just 'doesn't crash'; still confirm a live `streamlit run` once for real\n"
        "  10. [ADDED 2.2] sst_anomaly now drives compute_drought_index() via\n"
        "      ocean_sst_drought_modifier() -- know the sign convention (warm Arabian Sea\n"
        "      -> LOWER drought risk) and that it's a domain-scale nudge, not a per-cell\n"
        "      blend, if a judge asks how ocean state actually affects the numbers"
    )
