"""
data_pipeline.py — ORBIT-MIND data ingestion and grid alignment.

Aligns four data streams to a unified 0.25° × 0.25° grid over India
(8°N–37°N, 68°E–97°E, approximately 4,060 land cells).

Data sources:
  1. NEPS-G ensemble (23 members, 0.12°) — from NCMRWF portal or TIGGE/CDS
  2. IMD GEFS ensemble (21 members, 0.12°) — from NCMRWF/IMD portal
  3. IMD 0.25° gridded rainfall — observed, for calibration only
  4. MOSDAC INSAT-3DS OLR — for observation gap tracking (INSAT-3DS launched
     2024, supersedes INSAT-3D/3DR; same OLR product code family on MOSDAC)
  5. IMD Heavy Rainfall Warnings (district/sub-division, 3-tier Yellow/Orange/Red)
     — real endpoint: https://api.imd.gov.in (see fetch_imd_warnings())
  6. CWC River Stage data (real-time gauge network, 4×/day)
     — real portal: https://cwc.gov.in/flood-forecasting-hydrological-observation
     (see fetch_cwc_stage())
  7. GSI National Landslide Susceptibility Zonation Map (2023, static layer)
     — see load_gsi_susceptibility()

ORBIT-MIND 2.0 NOTE (sources 5-7 are new):
  Sources 1-4 have a real-data path AND a synthetic fallback already.
  Sources 5-7 follow the same pattern: the real endpoint/field structure
  is implemented and matches the documented public API, but cannot be
  exercised from a sandboxed build environment with no route to
  api.imd.gov.in / cwc.gov.in / GSI's GIS portal. Synthetic fallback is
  used automatically and is loudly flagged with a WARNING print, exactly
  like the existing NEPS-G/GEFS/MOSDAC fallbacks below. Do not present
  synthetic-fallback numbers to judges as if they were live data.

CRITICAL: Do NOT run this on hackathon day without pre-downloaded data.
  Data volumes are large (~5–20 GB for a 72-hour ensemble window) and
  NCMRWF download speeds are slow. Download the following before arrival:
    - NEPS-G + GEFS ensemble for July–August 2023 (validation period)
    - NEPS-G + GEFS ensemble for the most recent available 10-day window
    - IMDAA climatological spread statistics (pre-computed, ~500 MB)
    - MOSDAC OLR archive for the live demo period

Data portals:
  - NCMRWF: https://www.ncmrwf.gov.in/data/ (registration required)
  - TIGGE/CDS fallback: https://cds.climate.copernicus.eu (NEPS-G contribution)
  - MOSDAC: https://mosdac.gov.in
  - IMD: https://imdpune.gov.in

Usage:
    # Full pipeline (requires data in ./data/ directory)
    python data_pipeline.py --mode live --hours_ahead 72

    # Synthetic mode (no external data, for testing)
    python data_pipeline.py --mode synthetic

    # Validation mode (uses pre-downloaded 2023 monsoon data)
    python data_pipeline.py --mode validation --start 2023-07-01 --end 2023-08-31
"""

import argparse
import math
import os
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

# See demo_synthetic.py's top-of-file comment for the full explanation: this
# codebase prints arrows/math symbols throughout (including the WARNING
# messages in fetch_imd_warnings/fetch_cwc_stage/fetch_graphcast_openmeteo
# below), which crashes under Windows' default cp1252 console codec.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import requests
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_fill_holes

# ---------------------------------------------------------------------------
# Grid definition — fixed for all modules
# ---------------------------------------------------------------------------

INDIA_LON_MIN, INDIA_LON_MAX = 68.0, 97.0
INDIA_LAT_MIN, INDIA_LAT_MAX = 8.0, 37.0
GRID_RES = 0.25  # degrees

LONS = np.arange(INDIA_LON_MIN, INDIA_LON_MAX + GRID_RES, GRID_RES)
LATS = np.arange(INDIA_LAT_MIN, INDIA_LAT_MAX + GRID_RES, GRID_RES)
# BUG FIX: was N_LON, N_LAT = len(LONS), len(LATS) — names were swapped.
# All arrays use (N_LAT, N_LON) shape convention (row=lat, col=lon).
N_LAT, N_LON = len(LATS), len(LONS)

# Approximate land mask (True = land cell).
# In production: load from Natural Earth 10m land polygon shapefile.
# In demo/synthetic mode: use a rectangular mask excluding obvious ocean.
# Do NOT ship a hard-coded mask for the finale — load the shapefile.
def make_land_mask_real():
    """
    Real coastline-based land mask using the `global-land-mask` package
    (bundled GSHHG-derived raster, no network access needed at runtime).

    BUG FOUND AND FIXED: the previous implementation
    (`make_land_mask_synthetic`, kept below as a fallback) started from
    np.ones() — i.e. "everything is land" — and only carved out one small
    corner near the Andaman Sea. That gave a 98.8% land fraction over a
    bounding box that includes the entire Arabian Sea and Bay of Bengal.
    Every population-weighted and OPS-masked computation in this codebase
    was silently treating most of the Arabian Sea / Bay of Bengal as
    scoreable land. This real mask gives a land fraction of ~67%, which
    is what you'd expect for this bounding box (India + slivers of
    Pakistan/Nepal/Bangladesh/Myanmar/Tibet/Sri Lanka, minus two real seas).

    SEVERITY FIX (this version): the previous version of this function
    treated `global-land-mask` as an optional nicety — if the import
    failed, it printed a WARNING and silently returned the known-bad
    approximation above, letting the pipeline run to completion looking
    entirely normal in every way except one printed line in ~40 lines of
    startup stdout. That's the wrong default for a dependency this
    load-bearing: LAND_MASK (this function's return value) is imported by
    12 other modules in this package and multiplies into essentially
    every downstream computation — population weighting, OPS masking,
    priority-zone scoring, coverage optimization, twin state, InSAR
    deformation flagging, GEO/LEO scan sector selection. A missing
    optional dependency should degrade gracefully; a missing dependency
    that silently corrupts ~33% of the grid across nearly every layer of
    the system is a different severity class and should stop the run,
    not warn and continue. This function now raises by default when the
    package is missing, and requires an explicit, conscious opt-in
    (the ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK=1 environment variable)
    to proceed with the known-bad approximation — e.g. for a genuinely
    constrained environment where the package can't be installed. The
    decision moves from "whoever reads the startup log notices the
    warning" to "the run doesn't start at all unless someone consciously
    chose the degraded mode."
    """
    try:
        from global_land_mask import globe
    except ImportError:
        if os.environ.get("ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK") == "1":
            print(
                "WARNING: `global-land-mask` package not installed, but "
                "ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK=1 is set, so proceeding "
                "with the known-inaccurate rectangular land-mask approximation "
                "anyway. Population weighting and OPS masking will be wrong "
                "over the Arabian Sea / Bay of Bengal (~33% of the grid) for "
                "this entire run."
            )
            return make_land_mask_synthetic()
        raise RuntimeError(
            "`global-land-mask` package is not installed (pip install "
            "global-land-mask). This is a HARD requirement, not an optional "
            "one: LAND_MASK is used by 12 other modules in this package and "
            "multiplies into population weighting, OPS masking, coverage "
            "optimization, twin state, and InSAR deformation flagging. "
            "Without it, the fallback rectangular approximation silently "
            "treats ~33% of the grid (the Arabian Sea and Bay of Bengal) as "
            "scoreable land, corrupting nearly every downstream computation "
            "with no error raised anywhere.\n\n"
            "Fix: pip install global-land-mask --break-system-packages\n\n"
            "If you are in a genuinely constrained environment where that is "
            "not possible and you understand and accept the accuracy "
            "consequences above, set the environment variable "
            "ORBIT_MIND_ALLOW_APPROXIMATE_LAND_MASK=1 to proceed anyway."
        ) from None

    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    return globe.is_land(lat_grid, lon_grid)


def make_land_mask_synthetic():
    """
    DEPRECATED FALLBACK ONLY — kept for environments without
    `global-land-mask` installed. Known to be inaccurate (see
    make_land_mask_real() docstring): treats ~99% of the bounding box as
    land. Do not use this as the primary mask if the real package is
    available.
    """
    mask = np.ones((N_LAT, N_LON), dtype=bool)
    # Exclude Sri Lanka / Andaman Sea area roughly
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    # Simple heuristic: exclude cells where both lon > 92 and lat < 12
    mask[(lat_grid < 10) & (lon_grid > 92)] = False
    return mask

LAND_MASK = make_land_mask_real()

# ---------------------------------------------------------------------------
# GRIB2 loading utilities
# ---------------------------------------------------------------------------

REQUIRED_VARS = {
    "tp":  "Total precipitation (kg/m²/6h or mm/6h)",
    "t2m": "2m air temperature (K)",
    "olr": "Outgoing Longwave Radiation (W/m²)",
    "msl": "Mean sea level pressure (Pa)",
}

def load_grib2_ensemble(grib_path: str, variable: str, n_members: int) -> np.ndarray:
    """
    Load a GRIB2 ensemble file and return an array of shape
    (n_members, n_time, lat_native, lon_native).

    Requires cfgrib:
        pip install cfgrib eccodes --break-system-packages

    Returns np.ndarray with native NEPS-G/GEFS 0.12° resolution.
    Caller is responsible for regridding to 0.25°.

    Notes:
    - NEPS-G GRIB2 uses shortName 'tp' for total precipitation.
    - GEFS may use 'apcp'. Check with: cfgrib.open_dataset(path).data_vars
    - Member index in GRIB2 is the 'number' coordinate.

    If cfgrib fails with a 'no index file found' error, run:
        cfgrib list <file.grib2>
    and check that the variable shortName matches what you pass here.
    """
    try:
        import cfgrib
    except ImportError:
        raise ImportError(
            "cfgrib not installed. Run: pip install cfgrib eccodes --break-system-packages"
        )

    grib_path = Path(grib_path)
    if not grib_path.exists():
        raise FileNotFoundError(
            f"GRIB2 file not found: {grib_path}\n"
            f"Download from NCMRWF portal or TIGGE/CDS before the hackathon."
        )

    ds = cfgrib.open_dataset(
        str(grib_path),
        filter_by_keys={"shortName": variable},
        indexing_rule="eccodes",
    )

    if "number" not in ds.dims:
        raise ValueError(
            f"Expected 'number' dimension (ensemble members) in {grib_path}.\n"
            f"Check that you downloaded the ensemble (perturbed) product, "
            f"not the deterministic control only."
        )

    data = ds[variable].values  # shape: (n_members, n_time, lat, lon)
    actual_members = data.shape[0]
    if actual_members != n_members:
        print(
            f"WARNING: Expected {n_members} ensemble members, found {actual_members}. "
            f"Proceeding with {actual_members}."
        )

    return data, ds["latitude"].values, ds["longitude"].values


def regrid_to_025(
    data: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    method: str = "linear",
) -> np.ndarray:
    """
    Bilinear regrid from native resolution (e.g., 0.12°) to 0.25°.

    data shape: (..., n_lat_src, n_lon_src)
    Returns: (..., N_LAT, N_LON) on the ORBIT-MIND grid.

    Notes:
    - NEPS-G lats may be descending (90 → −90). Check with src_lats[0] > src_lats[-1].
    - If descending, flip the lat axis before interpolating.
    - This function handles both ascending and descending lat ordering.
    """
    if src_lats[0] > src_lats[-1]:
        data = data[..., ::-1, :]
        src_lats = src_lats[::-1]

    original_shape = data.shape[:-2]
    n_pts = int(np.prod(original_shape)) if original_shape else 1
    flat = data.reshape(n_pts, len(src_lats), len(src_lons))

    target_lon_grid, target_lat_grid = np.meshgrid(LONS, LATS)
    target_pts = np.column_stack([target_lat_grid.ravel(), target_lon_grid.ravel()])

    regridded = np.zeros((n_pts, N_LAT, N_LON))
    for i in range(n_pts):
        interp = RegularGridInterpolator(
            (src_lats, src_lons), flat[i], method=method, bounds_error=False,
            fill_value=np.nan,
        )
        regridded[i] = interp(target_pts).reshape(N_LAT, N_LON)

    return regridded.reshape(original_shape + (N_LAT, N_LON))


# ---------------------------------------------------------------------------
# MOSDAC INSAT observation gap tracking
# ---------------------------------------------------------------------------

def load_mosdac_olr(data_dir: str, start: datetime, end: datetime) -> xr.Dataset:
    """
    Load INSAT-3DS Level-2 OLR (Outgoing Longwave Radiation, proxy for
    cloud-top temperature) from MOSDAC HDF5/NetCDF archive.

    INSAT-3DS launched February 17, 2024 (GSLV-F14) and supersedes INSAT-3D
    (2013) / INSAT-3DR (2016) for this product family. MOSDAC's file-naming
    convention uses the satellite ID in the product code (3D / 3DR / 3DS),
    so the 3D-era product code "INSAT3D_MER_L2B_OLR" becomes
    "INSAT3DS_MER_L2B_OLR" for 3DS-era files — same OLR retrieval algorithm
    and variable name ('OLR'), different satellite ID token.
    Available at: https://mosdac.gov.in (registered access required).

    Returns an xarray Dataset with dimensions (time, lat, lon).
    NaN where cloud-covered or instrument gap.

    In demo/synthetic mode, this function returns a synthetic dataset
    with random cloud-cover patterns.
    """
    data_path = Path(data_dir) / "mosdac_olr"

    if not data_path.exists():
        print(
            f"WARNING: MOSDAC data directory not found at {data_path}.\n"
            f"Falling back to synthetic observation gap data for demo mode.\n"
            f"Download real MOSDAC OLR from https://mosdac.gov.in before the finale."
        )
        return _synthetic_olr(start, end)

    # Load real MOSDAC data
    nc_files = sorted(data_path.glob("*.nc")) + sorted(data_path.glob("*.h5"))
    if not nc_files:
        print("WARNING: No MOSDAC files found. Using synthetic data.")
        return _synthetic_olr(start, end)

    datasets = [xr.open_dataset(f) for f in nc_files]
    ds = xr.concat(datasets, dim="time")

    # Regrid to 0.25° if needed
    if abs(float(ds.lat[1] - ds.lat[0])) < 0.2:
        olr_vals = ds["OLR"].values
        src_lats = ds["lat"].values
        src_lons = ds["lon"].values
        regridded = regrid_to_025(olr_vals, src_lats, src_lons)
        times = ds["time"].values
        ds = xr.Dataset(
            {"OLR": (["time", "lat", "lon"], regridded)},
            coords={"time": times, "lat": LATS, "lon": LONS},
        )

    return ds.sel(time=slice(str(start), str(end)))


def _synthetic_olr(start: datetime, end: datetime) -> xr.Dataset:
    """Generate synthetic OLR for testing. Cloud cover modelled as random patches."""
    n_hours = int((end - start).total_seconds() / 1800)  # 30-min steps
    times = [start + timedelta(minutes=30 * i) for i in range(n_hours)]

    rng = np.random.default_rng(seed=42)
    olr = rng.uniform(200, 320, (n_hours, N_LAT, N_LON))
    # Add cloud patches (NaN where cloudy)
    cloud_mask = rng.uniform(0, 1, (n_hours, N_LAT, N_LON)) < 0.3  # 30% cloud cover
    olr[cloud_mask] = np.nan

    return xr.Dataset(
        {"OLR": (["time", "lat", "lon"], olr)},
        coords={"time": times, "lat": LATS, "lon": LONS},
    )


def compute_observation_gap(olr_ds: xr.Dataset, as_of: datetime) -> np.ndarray:
    """
    For each grid cell, return hours since last cloud-free observation
    (i.e., last non-NaN INSAT OLR), as of `as_of` timestamp.

    Returns np.ndarray of shape (N_LAT, N_LON), values in hours.
    Cells never observed return 168 (one week cap).

    BUG FIX: Original implementation used a Python for-loop over time steps,
    making it O(n_time * N_LAT * N_LON) with per-element Python overhead.
    For 7 days of 30-min MOSDAC data (336 steps) over a 117×117 grid, this
    is ~4.6M Python-level operations — approximately 30–60 seconds.
    Fixed by fully vectorised numpy: compute hours_ago for all time steps,
    mask NaN positions, then take the minimum per cell.
    """
    MAX_GAP_HOURS = 168.0
    olr_sel = olr_ds.sel(time=slice(None, str(as_of)))
    olr = olr_sel["OLR"].values          # (n_time, N_LAT, N_LON)
    times = olr_sel["time"].values       # (n_time,)

    if len(times) == 0:
        return np.full((N_LAT, N_LON), MAX_GAP_HOURS)

    as_of_ns = np.datetime64(as_of)
    hours_ago = (as_of_ns - times) / np.timedelta64(1, "h")   # (n_time,)

    # Mask: True where OLR is observed (not NaN). Shape (n_time, N_LAT, N_LON).
    observed = ~np.isnan(olr)

    # For each cell, replace unobserved time steps with +inf so they never win
    # the minimum, then take element-wise min over the time axis.
    hours_ago_3d = hours_ago[:, np.newaxis, np.newaxis]   # broadcast-ready
    gap_candidates = np.where(observed, hours_ago_3d, np.inf)
    gap = np.min(gap_candidates, axis=0)                  # (N_LAT, N_LON)

    # Cap at MAX_GAP_HOURS and replace inf (never observed) with MAX_GAP_HOURS
    gap = np.where(np.isinf(gap), MAX_GAP_HOURS, gap)
    gap = np.clip(gap, 0.0, MAX_GAP_HOURS)
    return gap


# ---------------------------------------------------------------------------
# IMDAA climatological spread loading
# ---------------------------------------------------------------------------

def load_imdaa_clim_spread(clim_dir: str) -> dict:
    """
    Load pre-computed climatological ensemble spread from IMDAA reanalysis.

    These are the baseline spread values used to normalize NEPS-G spread
    in ensemble_state.py. Must be pre-computed from IMDAA before the hackathon.

    Expected files in clim_dir:
      clim_spread_tp.npy   — shape (N_LAT, N_LON), float32
      clim_spread_t2m.npy  — shape (N_LAT, N_LON), float32
      clim_spread_olr.npy  — shape (N_LAT, N_LON), float32

    If files are missing, returns conservative uniform spread (demotes OPS
    reliability — flag this in the presentation).
    """
    clim_dir = Path(clim_dir)
    clim = {}
    variables = ["tp", "t2m", "olr"]

    for var in variables:
        fpath = clim_dir / f"clim_spread_{var}.npy"
        if fpath.exists():
            arr = np.load(fpath)
            if arr.shape != (N_LAT, N_LON):
                raise ValueError(
                    f"Climatological spread array for {var} has wrong shape "
                    f"{arr.shape}, expected ({N_LAT}, {N_LON}). "
                    f"Re-run pre-computation script with correct grid."
                )
            clim[var] = arr
        else:
            print(
                f"WARNING: Climatological spread for {var} not found at {fpath}.\n"
                f"Using uniform fallback (spread = 1.0 everywhere).\n"
                f"Normalized OPS will not be cross-seasonally comparable.\n"
                f"Pre-compute from IMDAA before the hackathon."
            )
            clim[var] = np.ones((N_LAT, N_LON), dtype=np.float32)

    return clim


def precompute_imdaa_clim_spread(imdaa_dir: str, output_dir: str, years: list = None):
    """
    One-time pre-computation: compute climatological standard deviation
    of daily precipitation, temperature, and OLR from IMDAA reanalysis
    (1980–2020), save to output_dir.

    Run this ONCE before the hackathon. Takes ~2–4 hours depending on
    data volume and machine. Output files are small (~15 MB total).

    Uses only the monsoon season (June–September) if years is None,
    to avoid mixing monsoon and non-monsoon climatologies.
    Rationale: OPS will be highest during monsoon; the normalization
    should reflect the typical spread *during that season*.
    """
    if years is None:
        years = list(range(1980, 2021))

    imdaa_dir = Path(imdaa_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all monsoon-season (JJAS) daily values from IMDAA
    # IMDAA format: NetCDF at rds.ncmrwf.gov.in, variable names vary by version
    # Check the portal documentation for exact variable names.
    # Typical IMDAA variable names: 'apcp_sfc' (precip), 'tmp_2m' (T2m)

    print(f"Pre-computing IMDAA climatological spread for {len(years)} years...")
    print("NOTE: This requires IMDAA data to be already downloaded.")
    print("Expected path format: {imdaa_dir}/IMDAA_{year}.nc")

    all_tp, all_t2m, all_olr = [], [], []

    for year in years:
        nc_path = imdaa_dir / f"IMDAA_{year}.nc"
        if not nc_path.exists():
            print(f"  Skipping {year}: file not found.")
            continue

        ds = xr.open_dataset(nc_path)
        # Select monsoon season (June–September)
        ds_monsoon = ds.sel(time=ds.time.dt.month.isin([6, 7, 8, 9]))

        for var_key, var_name, store_list in [
            ("tp", "apcp_sfc", all_tp),
            ("t2m", "tmp_2m", all_t2m),
            ("olr", "olr_top", all_olr),
        ]:
            if var_name in ds_monsoon:
                arr = ds_monsoon[var_name].values  # (time, lat, lon)
                src_lats = ds_monsoon["lat"].values
                src_lons = ds_monsoon["lon"].values
                regridded = regrid_to_025(arr, src_lats, src_lons)
                store_list.append(regridded)

    for var_key, store_list, fname in [
        ("tp", all_tp, "clim_spread_tp.npy"),
        ("t2m", all_t2m, "clim_spread_t2m.npy"),
        ("olr", all_olr, "clim_spread_olr.npy"),
    ]:
        if store_list:
            stacked = np.concatenate(store_list, axis=0)  # (total_days, N_LAT, N_LON)
            spread = np.std(stacked, axis=0).astype(np.float32)
            # Guard against zero spread (e.g., desert cells with always-zero precip)
            spread = np.where(spread < 1e-6, 1e-6, spread)
            np.save(output_dir / fname, spread)
            print(f"  Saved {fname}: mean spread = {spread.mean():.4f}")
        else:
            print(f"  WARNING: No data for {var_key}, skipping.")


# ---------------------------------------------------------------------------
# Geodesic helper (used by CWC station→cell mapping below)
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km. Used instead of flat-Earth lat/lon
    distance because CWC's 50 km station radius is small enough that the
    flat-Earth error is modest but not negligible at India's latitudes
    (~1-3% error at 30 km, growing with latitude) — cheap to do right."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(math.sqrt(min(1.0, a)))


# ---------------------------------------------------------------------------
# IMPROVEMENT 2 — IMD Heavy Rainfall Warnings (fifth OPS term, w5)
# ---------------------------------------------------------------------------
#
# Real endpoint: https://api.imd.gov.in/public — documented sample response
# (verified against api.imd.gov.in/public/api_reference.html):
#   [{"date_obs": "2023-09-18", "SUBDIV": "Gangetic West Bengal",
#     "day1_color": "#FFFF00", "day1_warning": "Heavy Rain and Thunderstorm",
#     "day2_color": ..., ... "day5_color": ..., "day5_warning": ...}]
#
# IMPORTANT CORRECTION vs. the original improvement spec: this public
# bulletin is at METEOROLOGICAL SUBDIVISION granularity (36 subdivisions,
# e.g. "Kerala", "Gangetic West Bengal") — coarser than "district-level".
# IMD does publish finer District Wise Nowcast and Station Wise Nowcast
# APIs, but those require registered API-key access we cannot exercise
# from this sandbox. The subdivision-level color/warning fields above are
# the ones with a documented, verifiable public schema, so that's what
# this module implements. Swap in district polygons + the District Wise
# Nowcast endpoint without changing anything downstream of
# `imd_warning_weight_grid()` — it only needs {region_name: tier}.

IMD_COLOR_HEX = {
    "red":    "#FF0000",
    "orange": "#FFA500",
    "yellow": "#FFFF00",
}

# tier -> w5 contribution, exactly as specified in Improvement 2
IMD_TIER_WEIGHT = {
    "Red":    1.0,
    "Orange": 0.6,
    "Yellow": 0.3,
    "None":   0.0,
}

IMD_API_SUBDIVISION_URL = "https://api.imd.gov.in/public/subdivisionwise_warning"  # see note above

# Coarse rectangular proxies for IMD meteorological subdivisions that matter
# most for disaster tasking (landslide/flood-prone). Real production should
# load IMD's actual subdivision shapefile (36 polygons) instead of boxes.
# (lat_min, lat_max, lon_min, lon_max)
IMD_SUBDIVISION_BBOX = {
    "Kerala":                      (8.0, 12.8, 74.8, 77.5),
    "Coastal Karnataka":           (12.6, 15.0, 74.0, 75.5),
    "Konkan & Goa":                (15.0, 20.5, 72.6, 74.0),
    "Madhya Maharashtra":          (17.5, 21.5, 73.5, 78.0),
    "Himachal Pradesh":            (30.4, 33.3, 75.5, 79.0),
    "Uttarakhand":                 (28.7, 31.5, 77.5, 81.0),
    "Gangetic West Bengal":        (21.5, 25.0, 85.5, 89.5),
    "Assam & Meghalaya":           (24.0, 26.8, 89.7, 96.0),
    "Coastal Andhra Pradesh":      (13.5, 18.0, 79.5, 84.8),
    "Sub-Himalayan WB & Sikkim":   (26.3, 28.2, 87.8, 89.0),
}


def fetch_imd_warnings(data_dir: Optional[str] = None, as_of: Optional[datetime] = None,
                        status_out: Optional[dict] = None) -> dict:
    """
    Fetch the current IMD subdivision-wise Heavy Rainfall Warning tier.

    Real path: GET https://api.imd.gov.in/public/subdivisionwise_warning
    (requires a registered API key per api.imd.gov.in onboarding — not
    available in this build environment). Expected to return the
    day1_color/day1_warning schema documented above; `day1_color` maps to
    a tier via IMD_COLOR_HEX, `day1_warning` is kept as free text for the
    NDMA brief.

    Args:
        status_out: if provided, this dict is mutated in place with
            status_out["imd_warnings"] = "cached" | "live" | "synthetic_fallback"
            so callers (e.g. run_pipeline.py's run summary) can report
            truthfully which path was actually used, instead of assuming.

    Returns: {subdivision_name: {"tier": "Red"/"Orange"/"Yellow"/"None",
                                  "warning_text": str, "color": str}}
    """
    if data_dir and Path(data_dir, "imd_warnings_latest.json").exists():
        if status_out is not None:
            status_out["imd_warnings"] = "cached"
        with open(Path(data_dir, "imd_warnings_latest.json")) as f:
            return json.load(f)

    try:
        resp = requests.get(IMD_API_SUBDIVISION_URL, timeout=5)
        resp.raise_for_status()
        records = resp.json()
        out = {}
        for rec in records:
            color = str(rec.get("day1_color", "")).lower()
            tier = next((t.title() for t, hexcode in IMD_COLOR_HEX.items()
                         if hexcode.lower() == color), "None")
            out[rec["SUBDIV"]] = {
                "tier": tier,
                "warning_text": rec.get("day1_warning", ""),
                "color": color,
            }
        if out:
            if status_out is not None:
                status_out["imd_warnings"] = "live"
            return out
        raise ValueError("Empty response body")
    except Exception as e:
        print(
            f"WARNING: Could not reach IMD API ({e}).\n"
            f"         Falling back to synthetic IMD warning tiers for demo mode.\n"
            f"         Real endpoint: {IMD_API_SUBDIVISION_URL} (requires registered API key,\n"
            f"         see https://api.imd.gov.in)."
        )
        if status_out is not None:
            status_out["imd_warnings"] = "synthetic_fallback"
        return _synthetic_imd_warnings(as_of)


def _synthetic_imd_warnings(as_of: Optional[datetime] = None) -> dict:
    """Synthetic IMD warning tiers — most subdivisions quiet, one or two
    elevated, so downstream OPS tests have something to detect."""
    rng = np.random.default_rng(seed=20260)
    out = {}
    tiers = ["None", "None", "None", "Yellow", "Orange"]
    for subdiv in IMD_SUBDIVISION_BBOX:
        tier = rng.choice(tiers)
        out[subdiv] = {
            "tier": tier,
            "warning_text": "Synthetic demo warning" if tier != "None" else "",
            "color": IMD_COLOR_HEX.get(tier.lower(), ""),
        }
    return out


def imd_warning_weight_grid(warnings: dict) -> np.ndarray:
    """
    Rasterize subdivision-level IMD warnings onto the (N_LAT, N_LON) grid.
    Each cell takes the weight of whichever subdivision box contains it;
    cells outside every known subdivision box get 0.0 (no information,
    not "safe" — this is a coverage gap of the demo bounding-box proxy,
    not a claim that those areas have no risk).
    """
    weight = np.zeros((N_LAT, N_LON))
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    for subdiv, (lat_min, lat_max, lon_min, lon_max) in IMD_SUBDIVISION_BBOX.items():
        info = warnings.get(subdiv)
        if info is None:
            continue
        w = IMD_TIER_WEIGHT.get(info["tier"], 0.0)
        if w <= 0:
            continue
        in_box = (lat_grid >= lat_min) & (lat_grid <= lat_max) & \
                 (lon_grid >= lon_min) & (lon_grid <= lon_max)
        weight = np.maximum(weight, np.where(in_box, w, 0.0))
    return weight


# ---------------------------------------------------------------------------
# IMPROVEMENT 3 — CWC River Stage (sixth OPS term, w6)
# ---------------------------------------------------------------------------
#
# CORRECTION vs. the original improvement spec: CWC's real flood
# classification is NOT a single stage_ratio against one "danger_level".
# Verified against cwc.gov.in/flood-forecasting-hydrological-observation:
# every gauge site carries THREE reference levels — Warning Level (WL),
# Danger Level (DL), and Highest Flood Level (HFL) — and the situation is
# categorized as:
#   Normal        : current_level <  WL                 -> weight 0.0
#   Above Normal  : WL <= current_level <  DL  (Yellow)  -> weight 0.3
#   Severe        : DL <= current_level <  HFL (Orange)  -> weight 0.7
#   Extreme       : current_level >= HFL        (Red)    -> weight 1.0
# Using only one threshold (the spec's 0.85/0.70-of-danger-level cutoffs)
# collapses Above-Normal and Severe into one bucket — not what CWC
# actually publishes. This implementation uses the real three-level system.
#
# Station count: the spec's "591 real-time flood forecasting stations"
# could not be traced to a single current CWC document. Current PIB
# parliamentary-answer figures put CWC's flood-forecasting network at
# roughly 330-340 stations; other CWC monitoring totals run higher
# depending on what's counted. This module does not hardcode a count —
# it works on whatever station list it's given.

CWC_TIER_WEIGHT = {
    "Extreme":      1.0,   # Red bulletin   — >= Highest Flood Level
    "Severe":       0.7,   # Orange bulletin — >= Danger Level
    "Above Normal": 0.3,   # Yellow bulletin — >= Warning Level
    "Normal":       0.0,
}

CWC_PORTAL_URL = "https://cwc.gov.in/flood-forecasting-hydrological-observation"
CWC_STATION_RADIUS_KM = 50.0  # per Improvement 3 spec


# ── Open-Meteo GraphCast (real AI nowcast source) ────────────────────────────
# Open-Meteo serves DeepMind's operational GraphCast forecast (GraphCast run
# on GFS initial conditions) as a free, no-API-key JSON endpoint. This is the
# pragmatic real-data path used in place of self-hosting GraphCast (JAX + a
# ~1GB checkpoint + GPU-preferred inference is not hackathon-feasible; see
# nowcast_model.py's module docstring for the full reasoning).
#
# IMPORTANT — this is a POINT api, not a bulk grid download. Every land cell
# in ORBIT-MIND's grid must be queried individually, batched at up to 1000
# comma-separated coordinates per request (Open-Meteo's documented per-request
# location cap). For ~9,100 land cells that's ~10 HTTP calls, not 9,100.
#
# NOT LIVE-TESTED FROM THIS SANDBOX: this build environment's network egress
# does not reach api.open-meteo.com, so this function's request/response
# handling is verified against Open-Meteo's published documentation and a
# mocked-response regression test (see demo_synthetic.py), not a live call.
# Run one real smoke test (a single small batch) before relying on this for
# the finale — see schedule_30h.md's pre-finale checklist.
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GRAPHCAST_MODEL = "gfs_graphcast025"
OPEN_METEO_BATCH_SIZE = 1000  # Open-Meteo's documented per-request location cap


def fetch_graphcast_openmeteo(data_dir: Optional[str] = None, as_of: Optional[datetime] = None,
                               status_out: Optional[dict] = None) -> Optional[np.ndarray]:
    """
    Fetch real GraphCast 6h precipitation forecast via Open-Meteo's free API.

    Real path: GET https://api.open-meteo.com/v1/forecast with
    models=gfs_graphcast025, batched over every land cell in ORBIT-MIND's
    grid (see OPEN_METEO_BATCH_SIZE note above). GraphCast on Open-Meteo
    natively outputs 6-hourly steps; Open-Meteo serves it hourly-interpolated,
    so this function sums the 6 hourly values covering the current window to
    reconstruct total_precipitation_6hr — the same variable name GraphCast's
    own paper (Lam et al. 2023) uses.

    Unlike fetch_imd_warnings/fetch_cwc_stage, this source needs no
    registered API key and no scraping seam — the free tier is always
    reachable in principle, so a total failure here is more likely a
    transient network issue than a structural access gap. This function
    still falls back to a clearly-labeled None on total failure; it is the
    caller's (PrecipNowcaster's) job to decide whether to surface that as a
    hard error or degrade to demo mode, and to say so honestly in
    run_summary.json — this function does not silently manufacture data.

    Args:
        status_out: if provided, mutated with
            status_out["graphcast_precip"] = "cached" | "live" | "unreachable"
            status_out["graphcast_precip_failed_cells"] = int (live path only)

    Returns:
        (N_LAT, N_LON) float32, mm accumulated over 6h, NaN over ocean and
        over any individual cell whose fetch failed. None if the entire
        fetch failed (network error, non-200, or every cell empty) — the
        caller must handle this, not assume a valid array.
    """
    cache_path = Path(data_dir, "graphcast_openmeteo_latest.npy") if data_dir else None
    if cache_path and cache_path.exists():
        if status_out is not None:
            status_out["graphcast_precip"] = "cached"
        return np.load(cache_path)

    land_indices = np.argwhere(LAND_MASK)  # (n_land, 2) of (lat_idx, lon_idx)
    precip = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    n_failed = 0

    try:
        for start in range(0, len(land_indices), OPEN_METEO_BATCH_SIZE):
            batch = land_indices[start:start + OPEN_METEO_BATCH_SIZE]
            lats = [float(LATS[i]) for i, j in batch]
            lons = [float(LONS[j]) for i, j in batch]
            resp = requests.get(OPEN_METEO_FORECAST_URL, params={
                "latitude": ",".join(f"{v:.3f}" for v in lats),
                "longitude": ",".join(f"{v:.3f}" for v in lons),
                "hourly": "precipitation",
                "models": OPEN_METEO_GRAPHCAST_MODEL,
                "forecast_days": 1,
                "cell_selection": "nearest",
            }, timeout=30)
            resp.raise_for_status()
            batch_data = resp.json()
            # Multi-location requests return a JSON array, one object per
            # location, in the same order the coordinates were submitted.
            # A single-location request returns one object, not an array —
            # normalize so the loop below is uniform.
            if isinstance(batch_data, dict):
                batch_data = [batch_data]
            if len(batch_data) != len(batch):
                raise ValueError(
                    f"Open-Meteo returned {len(batch_data)} locations for a "
                    f"{len(batch)}-location request — response/request "
                    f"coordinate count mismatch, cannot trust cell alignment"
                )
            for (i, j), loc in zip(batch, batch_data):
                hourly_precip = (loc.get("hourly") or {}).get("precipitation")
                if not hourly_precip or len(hourly_precip) < 6:
                    n_failed += 1
                    continue
                precip[i, j] = float(np.nansum(hourly_precip[:6]))

        if np.all(np.isnan(precip[LAND_MASK])):
            raise ValueError("every land cell came back empty — treating as total failure")

        if status_out is not None:
            status_out["graphcast_precip"] = "live"
            status_out["graphcast_precip_failed_cells"] = int(n_failed)
        if data_dir:
            Path(data_dir).mkdir(parents=True, exist_ok=True)
            np.save(cache_path, precip)
        return precip

    except Exception as e:
        print(
            f"WARNING: Open-Meteo GraphCast fetch failed entirely ({e}).\n"
            f"         Real endpoint: {OPEN_METEO_FORECAST_URL} "
            f"(models={OPEN_METEO_GRAPHCAST_MODEL}, no API key required).\n"
            f"         Caller must decide whether to hard-fail or fall back "
            f"to demo mode — this function will not silently invent data."
        )
        if status_out is not None:
            status_out["graphcast_precip"] = "unreachable"
        return None


def fetch_cwc_stage(data_dir: Optional[str] = None, as_of: Optional[datetime] = None,
                     status_out: Optional[dict] = None) -> list:
    """
    Fetch current CWC gauge-station levels.

    Real path: CWC does not publish a documented public JSON API the way
    IMD does — its flood-monitoring portal (cwc.gov.in) is HTML/table-based
    and station-level real-time data requires either scraping the rendered
    tables or going through India-WRIS. Both are network paths this sandbox
    cannot reach. This function is the seam: point it at a pre-scraped
    `cwc_stations_latest.json` (list of station dicts) and it will use it;
    otherwise it loudly falls back to a synthetic station network.

    Args:
        status_out: if provided, mutated with
            status_out["cwc_stations"] = "cached" | "synthetic_fallback".

    Each station dict (real or synthetic):
      {name, lat, lon, river, basin, warning_level_m, danger_level_m,
       highest_flood_level_m, current_level_m}
    """
    if data_dir and Path(data_dir, "cwc_stations_latest.json").exists():
        if status_out is not None:
            status_out["cwc_stations"] = "cached"
        with open(Path(data_dir, "cwc_stations_latest.json")) as f:
            return json.load(f)

    print(
        f"WARNING: No pre-fetched CWC station file found.\n"
        f"         Falling back to synthetic CWC station network for demo mode.\n"
        f"         Real source: {CWC_PORTAL_URL} (HTML tables; no public JSON API —\n"
        f"         scrape and cache to cwc_stations_latest.json before the finale, or\n"
        f"         use India-WRIS if a registered API key is obtained)."
    )
    if status_out is not None:
        status_out["cwc_stations"] = "synthetic_fallback"
    return _synthetic_cwc_stations()


def _synthetic_cwc_stations() -> list:
    """
    Representative synthetic gauge network across India's major flood-prone
    basins. Real station coordinates for flavor (approximate, public
    knowledge of major CWC gauge sites); levels are synthetic.
    """
    rng = np.random.default_rng(seed=20261)
    stations_static = [
        # (name, lat, lon, river, basin)
        ("Neamatighat",   26.78, 94.21, "Brahmaputra", "Brahmaputra"),
        ("Pandu",         26.18, 91.73, "Brahmaputra", "Brahmaputra"),
        ("Gandhi Ghat",   25.62, 85.14, "Ganga",        "Ganga"),
        ("Varanasi",      25.32, 83.01, "Ganga",        "Ganga"),
        ("Farakka",       24.80, 87.92, "Ganga",        "Ganga"),
        ("Garudeshwar",   21.90, 73.60, "Narmada",      "Narmada"),
        ("Polavaram",     17.25, 81.65, "Godavari",     "Godavari"),
        ("Bhadrachalam",  17.67, 80.89, "Godavari",     "Godavari"),
        ("Vijayawada",    16.51, 80.62, "Krishna",      "Krishna"),
        ("Mundali",       20.30, 85.85, "Mahanadi",     "Mahanadi"),
    ]
    stations = []
    for name, lat, lon, river, basin in stations_static:
        wl = 10.0
        dl = wl + rng.uniform(0.8, 1.5)
        hfl = dl + rng.uniform(0.5, 1.2)
        # Most stations Normal; one or two elevated, for test coverage.
        level = wl - rng.uniform(0.5, 2.0) if rng.random() > 0.2 else dl + rng.uniform(-0.3, 0.6)
        stations.append({
            "name": name, "lat": lat, "lon": lon, "river": river, "basin": basin,
            "warning_level_m": round(wl, 2),
            "danger_level_m": round(dl, 2),
            "highest_flood_level_m": round(hfl, 2),
            "current_level_m": round(float(level), 2),
        })
    return stations


def cwc_station_tier(station: dict) -> str:
    """Classify a single station into CWC's real four-tier system."""
    level = station["current_level_m"]
    if level >= station["highest_flood_level_m"]:
        return "Extreme"
    if level >= station["danger_level_m"]:
        return "Severe"
    if level >= station["warning_level_m"]:
        return "Above Normal"
    return "Normal"


def cwc_risk_weight_grid(stations: list, radius_km: float = CWC_STATION_RADIUS_KM) -> np.ndarray:
    """
    Map CWC stations onto the (N_LAT, N_LON) grid: each land cell takes the
    MAX tier weight among all stations within `radius_km` (haversine).

    O(n_land_cells x n_stations); for ~4,060 land cells and a station list
    in the hundreds this is well under a second. For the full ~330+ station
    real network, still trivial (~1.3M haversine calls, all vectorizable
    if this becomes a bottleneck — not needed at this scale).
    """
    weight = np.zeros((N_LAT, N_LON))
    if not stations:
        return weight

    station_weights = [(s["lat"], s["lon"], CWC_TIER_WEIGHT[cwc_station_tier(s)]) for s in stations]
    # Skip stations with zero weight — they can't raise any cell's max.
    active = [(lat, lon, w) for lat, lon, w in station_weights if w > 0]
    if not active:
        return weight

    for li in range(N_LAT):
        for lj in range(N_LON):
            best = 0.0
            cell_lat, cell_lon = LATS[li], LONS[lj]
            for s_lat, s_lon, w in active:
                # Cheap pre-filter in degrees (~1 deg =~111km) before haversine
                if abs(s_lat - cell_lat) > 1.0 or abs(s_lon - cell_lon) > 1.0:
                    continue
                if haversine_km(cell_lat, cell_lon, s_lat, s_lon) <= radius_km:
                    best = max(best, w)
            weight[li, lj] = best
    return weight


# ---------------------------------------------------------------------------
# IMPROVEMENT 4 — GSI Landslide Susceptibility (static OPS amplifier)
# ---------------------------------------------------------------------------

GSI_SUSCEPTIBILITY_WEIGHT = {
    "Very High": 0.30,
    "High":      0.20,
    "Moderate":  0.10,
    "Low":       0.03,
    "Very Low":  0.01,
}

GSI_PORTAL_NOTE = (
    "Real source: GSI National Landslide Susceptibility Zonation Map (2023), "
    "published via GSI's Bhukosh GIS portal (bhukosh.gsi.gov.in). Production "
    "path: rasterize the GSI shapefile's 5-class polygons to the ORBIT-MIND "
    "0.25 deg grid (one-time preprocessing), save as susceptibility_class.npy, "
    "map class -> weight via GSI_SUSCEPTIBILITY_WEIGHT. Cost: zero ongoing — "
    "this is a static layer, not a live fetch."
)


def load_gsi_susceptibility(raster_path: Optional[str] = None) -> np.ndarray:
    """
    Load the GSI susceptibility amplifier as a (N_LAT, N_LON) array of
    weights in {0.30, 0.20, 0.10, 0.03, 0.01}, used as a multiplicative
    OPS amplifier: ops *= (1 + amplifier).

    In demo/synthetic mode (no pre-rasterized file): approximates the
    real, well-documented geography of India's landslide-prone terrain —
    Very High over the Western Ghats escarpment (Kerala/Karnataka/Goa,
    including Wayanad and Idukki) and the Himalayan front (HP, Uttarakhand,
    Sikkim, NE hill states); Low/Very Low over the peninsular shield and
    the Indo-Gangetic Plain. This is a coarse geographic proxy for the
    real GSI product, NOT a rasterization of it — do not present these
    exact cell values to judges as GSI's official classification.
    """
    if raster_path and Path(raster_path).exists():
        arr = np.load(raster_path)
        if arr.shape != (N_LAT, N_LON):
            raise ValueError(f"GSI array shape {arr.shape} != ({N_LAT}, {N_LON}).")
        return arr

    print(
        "WARNING: GSI susceptibility raster not found. Using synthetic geographic\n"
        "         proxy (Western Ghats + Himalayan front = Very High) for demo mode.\n"
        f"         {GSI_PORTAL_NOTE}"
    )
    return _synthetic_gsi_susceptibility()


def _synthetic_gsi_susceptibility() -> np.ndarray:
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    weight = np.full((N_LAT, N_LON), GSI_SUSCEPTIBILITY_WEIGHT["Low"])

    # Western Ghats escarpment (Kerala, Karnataka, Goa, Maharashtra Sahyadri)
    western_ghats = (lat_grid >= 8.0) & (lat_grid <= 21.0) & \
                     (lon_grid >= 74.0) & (lon_grid <= 77.5)
    weight = np.where(western_ghats, GSI_SUSCEPTIBILITY_WEIGHT["Very High"], weight)

    # Himalayan front (HP, Uttarakhand, Sikkim, Darjeeling hills)
    himalayan_front = (lat_grid >= 28.5) & (lat_grid <= 35.0) & \
                       (lon_grid >= 75.0) & (lon_grid <= 89.0)
    weight = np.where(himalayan_front, GSI_SUSCEPTIBILITY_WEIGHT["Very High"], weight)

    # NE hill states (Meghalaya, Mizoram, Manipur hills)
    ne_hills = (lat_grid >= 22.0) & (lat_grid <= 26.5) & \
               (lon_grid >= 90.0) & (lon_grid <= 95.5)
    weight = np.where(ne_hills, GSI_SUSCEPTIBILITY_WEIGHT["High"], weight)

    # IGP and peninsular shield: Very Low (flat / stable craton)
    igp = (lat_grid >= 24.0) & (lat_grid <= 30.0) & (lon_grid >= 76.0) & (lon_grid <= 88.0)
    weight = np.where(igp, GSI_SUSCEPTIBILITY_WEIGHT["Very Low"], weight)

    weight = np.where(LAND_MASK, weight, 0.0)
    return weight


# ---------------------------------------------------------------------------
# IMPROVEMENT 6 (part 2) — monsoon cloud-probability field
# ---------------------------------------------------------------------------

def synthetic_t2m_field(month: int, seed: int = 20264) -> np.ndarray:
    """
    Synthetic 2m air temperature field (deg C) over the India grid.

    WHY THIS EXISTS: PS5 explicitly asks for a digital twin that is
    "extensible to other [climate] parameters (rainfall, temperature)".
    Prior to this addition, ORBIT-MIND never actually computed or stored
    a temperature field anywhere -- t2m appeared only as a comment string
    in ensemble_state.py. This function closes that specific gap.

    THIS IS A CLIMATOLOGICAL PROXY, NOT REANALYSIS DATA. It encodes two
    real, well-documented physical facts and nothing more:
      1. India cools with latitude / elevation (Himalayan foothills colder
         than the peninsula) -- approximated here as a linear latitude
         gradient, which is a crude stand-in for a real elevation-aware
         lapse-rate calculation against a DEM.
      2. India has a pre-monsoon hot season (Apr-May) and a monsoon-season
         cooling (Jun-Sep) relative to peak summer -- approximated with a
         simple month-indexed seasonal offset.
    Production path: IMDAA/ERA5 t2m reanalysis fields (same access path as
    load_imdaa_precip_olr() above), not this function.

    Returns
    -------
    (N_LAT, N_LON) float32, degrees Celsius, NaN over ocean.
    """
    rng = np.random.default_rng(seed=seed + month)
    seasonal_offset = {
        1: -6, 2: -3, 3: 2, 4: 6, 5: 8, 6: 4,
        7: 2, 8: 2, 9: 3, 10: 1, 11: -3, 12: -6,
    }.get(month, 0)
    lat_grid, _ = np.meshgrid(LATS, LONS, indexing="ij")
    # Baseline ~32C at the southern tip, cooling toward the Himalaya.
    base = 32.0 - 0.55 * (lat_grid - INDIA_LAT_MIN)
    noise = rng.normal(0, 1.2, (N_LAT, N_LON))
    t2m = base + seasonal_offset + noise
    return np.where(LAND_MASK, t2m, np.nan).astype(np.float32)


def synthetic_cloud_probability(month: int, seed: int = 20262) -> np.ndarray:
    """
    Continuous [0,1] cloud-cover probability per cell, consumed by the
    monsoon SAR-routing rule in coverage_optimizer.py.

    Monsoon (Jun-Sep) baseline ~0.70, non-monsoon baseline ~0.25 — these
    are presented as typical/qualitative figures consistent with the
    widely reported "60-80% monsoon cloud cover" characterization, NOT a
    verified point measurement from a single dataset. Real production
    path: derive from INSAT-3DS visible/IR imager cloud-mask product,
    same MOSDAC access path as load_mosdac_olr() above.
    """
    rng = np.random.default_rng(seed=seed + month)
    base = 0.70 if month in (6, 7, 8, 9) else 0.25
    noise = rng.normal(0, 0.12, (N_LAT, N_LON))
    cp = np.clip(base + noise, 0.0, 1.0)
    return np.where(LAND_MASK, cp, np.nan)


# ---------------------------------------------------------------------------
# Main pipeline runner
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Glacial Lake Proximity layer (from friend's version — Item 5)
# ---------------------------------------------------------------------------

# Top 15 NDMA/ICIMOD-flagged Potentially Dangerous Glacial Lakes (PDGLs).
# Sources: NDMA GLOF Guidelines (2020), Sattar et al. (2019),
#          ICIMOD HiMAP inventory (rds.icimod.org/metadataId=9361).
# Full ICIMOD inventory has ~190 PDGLs — download and replace this
# hardcoded list with the GIS layer before the finale.
PRIORITY_GLACIAL_LAKES = [
    {"name": "South Lhonak",    "lat": 27.91, "lon": 88.61},  # Sikkim — Oct 2023 GLOF
    {"name": "Gepang Gath",     "lat": 32.10, "lon": 77.05},  # HP
    {"name": "Shako Cho",       "lat": 27.85, "lon": 88.30},  # Sikkim
    {"name": "Raphstreng Tsho", "lat": 27.47, "lon": 90.28},  # Bhutan border
    {"name": "Thorthormi",      "lat": 27.50, "lon": 90.30},  # Bhutan border
    {"name": "Chorabari Tal",   "lat": 30.78, "lon": 79.08},  # Uttarakhand — 2013 GLOF
    {"name": "Kedarnath Lake",  "lat": 30.74, "lon": 79.07},  # Uttarakhand
    {"name": "Satopanth",       "lat": 30.74, "lon": 79.32},  # Uttarakhand
    {"name": "Bhilangna",       "lat": 30.78, "lon": 78.86},  # Uttarakhand
    {"name": "Nanga Parbat N",  "lat": 35.24, "lon": 74.59},  # J&K
    {"name": "Shayok",          "lat": 35.20, "lon": 77.50},  # Ladakh
    {"name": "Imja Tsho",       "lat": 27.90, "lon": 86.93},  # Nepal border
    {"name": "Tso Lhamo",       "lat": 27.98, "lon": 88.86},  # Sikkim north
    {"name": "Zemu",            "lat": 27.72, "lon": 88.52},  # Sikkim
    {"name": "Gangotri",        "lat": 30.93, "lon": 79.07},  # Uttarakhand
]


def load_glacial_lake_layer(
    icimod_path: Optional[str] = None,
    influence_radius_deg: float = 0.5,
) -> np.ndarray:
    """
    Build a glacial lake proximity risk layer on the 0.25° India grid.

    For each NDMA/ICIMOD-flagged PDGL, assign risk = 1.0 at the lake cell,
    decaying exponentially with distance up to influence_radius_deg.

    influence_radius_deg = 0.5° ≈ 55 km — appropriate for Teesta-scale
    downstream catchments.

    Production path: download ICIMOD HiMAP GIS layer (~190 lakes) from
    rds.icimod.org/metadataId=9361, rasterize to 0.25° grid, save as
    ./data/glacial_lakes.npy, and pass that path here.

    Fallback: uses PRIORITY_GLACIAL_LAKES hardcoded list (15 highest-priority
    NDMA-flagged lakes). Label synthetic in run summary.

    Returns np.ndarray of shape (N_LAT, N_LON), values in [0, 1].
    """
    if icimod_path and Path(icimod_path).exists():
        arr = np.load(icimod_path)
        if arr.shape == (N_LAT, N_LON):
            return arr.astype(np.float32)
        print(f"WARNING: glacial_lakes.npy shape {arr.shape} != ({N_LAT},{N_LON}). "
              f"Using hardcoded fallback.")

    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    risk = np.zeros((N_LAT, N_LON), dtype=np.float32)

    for lake in PRIORITY_GLACIAL_LAKES:
        r2 = (lat_grid - lake["lat"]) ** 2 + (lon_grid - lake["lon"]) ** 2
        risk += np.exp(-r2 / (influence_radius_deg ** 2))

    # Normalize to [0, 1]
    mx = float(risk.max())
    if mx > 0:
        risk = risk / mx

    # Apply land mask — ocean cells get 0
    risk = np.where(LAND_MASK, risk, 0.0)
    return risk


# ---------------------------------------------------------------------------
# Downstream Infrastructure Risk layer (from friend's version — Item 6)
# ---------------------------------------------------------------------------

# Major Indian dams used when NDMA registry GIS file is unavailable.
# Format: (name, dam_lat, dam_lon, storage_BCM)
# Storage used as a consequence-of-failure proxy — larger dams → higher weight.
# Source: CWC "Dams in India" (cwc.gov.in/major-dams), NDMA dam registry.
MAJOR_DAMS_FALLBACK = [
    ("Tehri",          30.38, 78.48,  3.54),
    ("Bhakra",         31.41, 76.43,  9.34),
    ("Hirakud",        21.52, 83.87,  5.82),
    ("Nagarjunasagar", 16.57, 79.32, 11.56),
    ("Sardar Sarovar", 21.83, 73.75,  9.50),
    ("Indira Sagar",   22.26, 76.47, 12.22),
    ("Rihand",         24.20, 83.02, 10.60),
    ("Chungthang",     27.61, 88.66,  0.11),  # Destroyed Sikkim GLOF Oct 2023
    ("Subansiri",      27.50, 94.67,  1.37),
    ("Pong",           32.00, 76.12,  7.29),
    ("Koyna",          17.40, 73.75,  2.80),
    ("Srisailam",      16.08, 78.88,  8.72),
    ("Bansagar",       24.19, 81.27,  5.84),
    ("Almatti",        16.33, 75.89,  6.93),
    ("Nathpa Jhakri",  31.56, 77.78,  0.04),  # Major HP hydropower
]


def load_infrastructure_risk_layer(
    ndma_registry_path: Optional[str] = None,
    upstream_radius_deg: float = 1.5,
) -> np.ndarray:
    """
    Build a downstream infrastructure risk layer on the 0.25° India grid.

    For each major dam, mark upstream catchment cells as high-risk.
    "Upstream" is approximated as cells within upstream_radius_deg north/
    northeast of the dam (valid for Himalayan rivers flowing south).
    Risk is scaled by log(storage) so larger dams generate wider influence.

    Production path: use CWC basin shapefiles for proper upstream masking.
    Fallback: MAJOR_DAMS_FALLBACK with geometric upstream approximation.

    Returns np.ndarray of shape (N_LAT, N_LON), values in [0, 1].
    """
    if ndma_registry_path and Path(ndma_registry_path).exists():
        arr = np.load(ndma_registry_path)
        if arr.shape == (N_LAT, N_LON):
            return arr.astype(np.float32)
        print(f"WARNING: infrastructure_risk.npy shape mismatch. Using fallback.")

    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    risk = np.zeros((N_LAT, N_LON), dtype=np.float32)

    for name, dam_lat, dam_lon, storage_bcm in MAJOR_DAMS_FALLBACK:
        r2 = (lat_grid - dam_lat) ** 2 + (lon_grid - dam_lon) ** 2
        # Mark upstream cells (lat > dam_lat for southward-flowing rivers)
        upstream_mask = lat_grid >= dam_lat
        proximity = np.exp(-r2 / (upstream_radius_deg ** 2))
        scale = float(np.log1p(max(storage_bcm, 0.01)))
        risk += (upstream_mask * proximity * scale).astype(np.float32)

    mx = float(risk.max())
    if mx > 0:
        risk = risk / mx

    risk = np.where(LAND_MASK, risk, 0.0)
    return risk


class DataPipeline:
    """
    End-to-end data pipeline. Use in three modes:
      'live'       — uses pre-downloaded recent NEPS-G/GEFS data
      'synthetic'  — generates synthetic data for testing
      'validation' — uses pre-downloaded 2023 monsoon data

    Output: a dict with aligned numpy arrays ready for ensemble_state.py.
    """

    def __init__(self, data_dir: str = "./data", mode: str = "synthetic"):
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.clim_spread = load_imdaa_clim_spread(
            str(self.data_dir / "imdaa_clim")
        )
        print(f"DataPipeline initialized in mode='{mode}'.")
        print(f"Grid: {N_LAT}×{N_LON} cells, {GRID_RES}° resolution over India.")

    def run(self, start: datetime = None, hours_ahead: int = 72) -> dict:
        """
        Run the full pipeline. Returns a dict:
          {
            'ensemble_tp':   np.ndarray (n_members, n_time, N_LAT, N_LON),
            'ensemble_t2m':  np.ndarray (n_members, n_time, N_LAT, N_LON),
            'ensemble_olr':  np.ndarray (n_members, n_time, N_LAT, N_LON),
            'obs_gap':       np.ndarray (N_LAT, N_LON),  hours since last observation
            'clim_spread':   dict of np.ndarray (N_LAT, N_LON),
            'land_mask':     np.ndarray (N_LAT, N_LON), bool
            'lats':          np.ndarray (N_LAT,)
            'lons':          np.ndarray (N_LON,)
            'start':         datetime,
            'n_members':     int,
            'n_time':        int,
          }
        """
        if start is None:
            start = datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)

        if self.mode == "synthetic":
            return self._run_synthetic(start, hours_ahead)
        elif self.mode in ("live", "validation"):
            return self._run_real(start, hours_ahead)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _load_v2_layers(self, start: datetime) -> dict:
        """
        Load the three ORBIT-MIND 2.0 additions shared by both synthetic
        and real run paths: IMD warning grid (w5), CWC risk grid (w6),
        GSI susceptibility amplifier, and the monsoon cloud-probability
        field. Each individually falls back to a flagged synthetic value
        if its real source isn't reachable — see the WARNING prints from
        each fetch_*/load_* function for which ones actually went live.

        The 'data_source_status' key in the returned dict reports exactly
        which path each source took (cached / live / synthetic_fallback)
        so run_pipeline.py's summary can report this truthfully without
        relying on tautologically-wrong string checks.
        """
        status = {}

        imd_warnings = fetch_imd_warnings(data_dir=str(self.data_dir), status_out=status)
        imd_grid = imd_warning_weight_grid(imd_warnings)

        cwc_stations = fetch_cwc_stage(data_dir=str(self.data_dir), status_out=status)
        cwc_grid = cwc_risk_weight_grid(cwc_stations)

        gsi_raster = str(self.data_dir / "gsi_susceptibility.npy")
        gsi_grid = load_gsi_susceptibility(raster_path=gsi_raster)
        status["gsi_susceptibility"] = "cached" if Path(gsi_raster).exists() else "synthetic_fallback"

        cloud_prob = synthetic_cloud_probability(month=start.month)
        status["cloud_probability"] = "synthetic_proxy (real path: INSAT-3DS MOSDAC product)"

        # NEW from friend's version: glacial lake proximity (w7) + infra risk (w8)
        glacial_path = str(self.data_dir / "glacial_lakes.npy")
        glacial_grid = load_glacial_lake_layer(icimod_path=glacial_path)
        status["glacial_lake_layer"] = (
            "icimod_cached" if Path(glacial_path).exists()
            else "synthetic_fallback_15_priority_lakes"
        )

        infra_path = str(self.data_dir / "infrastructure_risk.npy")
        infra_grid = load_infrastructure_risk_layer(ndma_registry_path=infra_path)
        status["infrastructure_risk_layer"] = (
            "ndma_registry_cached" if Path(infra_path).exists()
            else "synthetic_fallback_15_major_dams"
        )

        return {
            "imd_warning_weight":         imd_grid,
            "imd_warnings_raw":           imd_warnings,
            "cwc_risk_weight":            cwc_grid,
            "cwc_stations_raw":           cwc_stations,
            "gsi_susceptibility_weight":  gsi_grid,
            "cloud_probability":          cloud_prob,
            "glacial_lake_weight":        glacial_grid,      # NEW (w7)
            "infrastructure_risk_weight": infra_grid,        # NEW (w8)
            "data_source_status":         status,
        }

    def _run_synthetic(self, start: datetime, hours_ahead: int) -> dict:
        """
        Generate physically-plausible synthetic ensemble data for testing.
        Does not require any downloaded data.
        """
        rng = np.random.default_rng(seed=12345)
        n_members = 44  # 23 NEPS-G + 21 GEFS
        n_time = hours_ahead // 6

        # Monsoon-like precipitation: higher in coastal/NE regions
        lon_grid, lat_grid = np.meshgrid(LONS, LATS)
        base_tp = np.exp(-((lat_grid - 15) ** 2) / 50) * 20  # mm/6h peak at 15°N
        base_tp += np.exp(-((lon_grid - 92) ** 2) / 30) * 15  # NE peak
        base_tp = np.clip(base_tp, 0, None)

        # Ensemble: all members share base + independent noise
        tp = np.zeros((n_members, n_time, N_LAT, N_LON))
        for m in range(n_members):
            for t in range(n_time):
                noise = rng.normal(0, 3.0 + 0.1 * t, (N_LAT, N_LON))
                tp[m, t] = np.clip(base_tp + noise, 0, None)

        # Inject high-uncertainty region (simulates a real active event)
        # North India zone: lat 28–34, lon 74–82
        # BUG FIX: extra_noise was added after np.clip, producing negative precip values.
        # Fix: add noise BEFORE the clip in the main loop, or clip after injection.
        north_india_mask = (
            (lat_grid >= 28) & (lat_grid <= 34) &
            (lon_grid >= 74) & (lon_grid <= 82)
        )
        for m in range(n_members):
            extra_noise = rng.normal(0, 8.0, (N_LAT, N_LON))
            extra_noise[~north_india_mask] = 0
            tp[m, 2] += extra_noise  # spike at t=2 (12 hours out)
            tp[m, 2] = np.clip(tp[m, 2], 0, None)  # re-clip after injection

        t2m = np.zeros((n_members, n_time, N_LAT, N_LON))
        for m in range(n_members):
            base_t = 310 - 1.5 * lat_grid  # K, decreases with latitude
            t2m[m] = base_t + rng.normal(0, 1.5, (n_time, N_LAT, N_LON))

        olr = np.zeros((n_members, n_time, N_LAT, N_LON))
        for m in range(n_members):
            base_olr = 250 + 0.5 * lat_grid  # W/m², increases with latitude
            olr[m] = base_olr + rng.normal(0, 10.0, (n_time, N_LAT, N_LON))

        # Synthetic observation gap — some cells have not been observed recently
        obs_gap = rng.uniform(0, 72, (N_LAT, N_LON))
        obs_gap[north_india_mask] = rng.uniform(36, 72, north_india_mask.sum())

        return {
            "ensemble_tp": tp,
            "ensemble_t2m": t2m,
            "ensemble_olr": olr,
            "obs_gap": obs_gap,
            "clim_spread": self.clim_spread,
            "land_mask": LAND_MASK,
            "lats": LATS,
            "lons": LONS,
            "start": start,
            "n_members": n_members,
            "n_time": n_time,
            "mode": "synthetic",
            **self._load_v2_layers(start),
        }

    def _run_real(self, start: datetime, hours_ahead: int) -> dict:
        """
        Load real NEPS-G + GEFS ensemble data from pre-downloaded files.

        Expected directory structure in self.data_dir:
          neps_g/   — NEPS-G GRIB2 files (23-member ensemble)
          gefs/     — IMD GEFS GRIB2 files (21-member ensemble)
          mosdac/   — INSAT OLR NetCDF files
          imdaa_clim/ — Climatological spread .npy files

        Note on GRIB2 file naming: NCMRWF uses date-based naming like
          NEPS_tp_2023070100.grib2 (total precip, 2023-07-01 00UTC init)
        Confirm naming convention when you download.
        """
        neps_dir = self.data_dir / "neps_g"
        gefs_dir = self.data_dir / "gefs"
        n_time = hours_ahead // 6

        print("Loading NEPS-G ensemble...")
        neps_tp, src_lats, src_lons = load_grib2_ensemble(
            str(neps_dir / f"NEPS_tp_{start:%Y%m%d%H}.grib2"), "tp", n_members=23
        )
        neps_tp_025 = regrid_to_025(neps_tp, src_lats, src_lons)

        neps_t2m, _, _ = load_grib2_ensemble(
            str(neps_dir / f"NEPS_t2m_{start:%Y%m%d%H}.grib2"), "2t", n_members=23
        )
        neps_t2m_025 = regrid_to_025(neps_t2m, src_lats, src_lons)

        # BUG FIX: was "dlwrf" (Downward LW Radiation). OLR is Outgoing = Upward LW.
        # GRIB2 shortName for upward LW at TOA is "ulwrf" or "ttr" depending on model.
        # NEPS-G uses "ulwrf". Check with: cfgrib.open_dataset(path).data_vars if unsure.
        neps_olr, _, _ = load_grib2_ensemble(
            str(neps_dir / f"NEPS_olr_{start:%Y%m%d%H}.grib2"), "ulwrf", n_members=23
        )
        neps_olr_025 = regrid_to_025(neps_olr, src_lats, src_lons)

        print("Loading IMD GEFS ensemble...")
        gefs_tp, src_lats_g, src_lons_g = load_grib2_ensemble(
            str(gefs_dir / f"GEFS_tp_{start:%Y%m%d%H}.grib2"), "tp", n_members=21
        )
        gefs_tp_025 = regrid_to_025(gefs_tp, src_lats_g, src_lons_g)

        gefs_t2m, _, _ = load_grib2_ensemble(
            str(gefs_dir / f"GEFS_t2m_{start:%Y%m%d%H}.grib2"), "2t", n_members=21
        )
        gefs_t2m_025 = regrid_to_025(gefs_t2m, src_lats_g, src_lons_g)

        gefs_olr, _, _ = load_grib2_ensemble(
            str(gefs_dir / f"GEFS_olr_{start:%Y%m%d%H}.grib2"), "ulwrf", n_members=21
        )
        gefs_olr_025 = regrid_to_025(gefs_olr, src_lats_g, src_lons_g)

        # Concatenate NEPS-G + GEFS into grand ensemble (44 members)
        # Slice to n_time steps
        ensemble_tp = np.concatenate([neps_tp_025[:, :n_time], gefs_tp_025[:, :n_time]], axis=0)
        ensemble_t2m = np.concatenate([neps_t2m_025[:, :n_time], gefs_t2m_025[:, :n_time]], axis=0)
        ensemble_olr = np.concatenate([neps_olr_025[:, :n_time], gefs_olr_025[:, :n_time]], axis=0)

        # Observation gap from MOSDAC
        olr_ds = load_mosdac_olr(str(self.data_dir / "mosdac"), start - timedelta(days=7), start)
        obs_gap = compute_observation_gap(olr_ds, start)

        n_members = ensemble_tp.shape[0]
        print(f"Grand ensemble ready: {n_members} members, {n_time} time steps.")

        return {
            "ensemble_tp": ensemble_tp,
            "ensemble_t2m": ensemble_t2m,
            "ensemble_olr": ensemble_olr,
            "obs_gap": obs_gap,
            "clim_spread": self.clim_spread,
            "land_mask": LAND_MASK,
            "lats": LATS,
            "lons": LONS,
            "start": start,
            "n_members": n_members,
            "n_time": n_time,
            "mode": self.mode,
            **self._load_v2_layers(start),
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ORBIT-MIND data pipeline")
    parser.add_argument("--mode", choices=["live", "synthetic", "validation"],
                        default="synthetic")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--hours_ahead", type=int, default=72)
    parser.add_argument("--start", type=str, default=None,
                        help="Start datetime (YYYY-MM-DDTHH:MM, UTC). Default: now.")
    args = parser.parse_args()

    start_dt = (datetime.fromisoformat(args.start) if args.start
                else datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0))

    pipeline = DataPipeline(data_dir=args.data_dir, mode=args.mode)
    state = pipeline.run(start=start_dt, hours_ahead=args.hours_ahead)

    print(f"\nPipeline complete.")
    print(f"  Ensemble shape (tp): {state['ensemble_tp'].shape}")
    print(f"  Observation gap: mean={state['obs_gap'].mean():.1f}h, "
          f"max={state['obs_gap'].max():.1f}h")
    print(f"  Land cells: {state['land_mask'].sum()} of {N_LAT * N_LON}")
