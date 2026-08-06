"""
derive_event_maps.py — turn raw downloaded historical data into the three
per-event arrays calibrate_weights() needs (spread_map, gap_map, roc_map),
plus event_cells.

WHY THIS FILE EXISTS: calibrate_weights()'s docstring tells you to collect
"NEPS-G + GEFS spread at T-24h" and affected-cell coordinates, but there is
no code anywhere in this repo that turns raw ensemble member data into a
spread_map — that logic lives in EnsembleState, which was built for the
live pipeline, not for offline historical calibration. This file is the
missing bridge: it reuses EnsembleState and compute_observation_gap()
exactly as-is (no reimplementation, no risk of the two diverging), applied
once per historical event instead of once per live pipeline run.

USAGE (run once per event, as you collect its raw data):
    from derive_event_maps import derive_event_maps
    derive_event_maps(
        event_id="02_fani_2019",
        ensemble_tp=tp_array,      # (n_members, n_time, N_LAT, N_LON)
        ensemble_t2m=t2m_array,    # same shape
        ensemble_olr=olr_array,    # same shape — FORECAST OLR from the
                                   # ensemble members, NOT observed OLR
        clim_spread={"tp": clim_tp, "t2m": clim_t2m, "olr": clim_olr},
        observed_olr_ds=olr_dataset,  # xarray Dataset, real MOSDAC/INSAT
                                      # OLR imagery, 'OLR' variable indexed
                                      # by 'time' — the OBSERVED field used
                                      # for the gap (cloud-free-observation)
                                      # calculation, separate from the
                                      # ensemble forecast OLR above
        as_of=datetime(...),          # the T-24h timestamp for this event
        event_cells=[(li, lj), ...],  # rasterized NDMA-affected cells
        output_dir="calibration_data",
    )

This does NOT fetch anything from TIGGE, MOSDAC, or NDMA for you — those
are real downloads/archival lookups only you can do (registration walls,
PDF parsing, manual district-to-grid-cell rasterization). This is the
mechanical step after you have the raw arrays in memory.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ensemble_state import EnsembleState
from data_pipeline import compute_observation_gap, N_LAT, N_LON, LAND_MASK


def derive_event_maps(
    event_id: str,
    ensemble_tp: np.ndarray,
    ensemble_t2m: np.ndarray,
    ensemble_olr: np.ndarray,
    clim_spread: dict,
    observed_olr_ds,
    as_of: datetime,
    event_cells: list,
    output_dir: str = "calibration_data",
) -> dict:
    """
    Derive spread_map, gap_map, roc_map for one historical event and save
    them (plus event_cells) to <output_dir>/<event_id>/.

    Returns the dict of arrays for immediate use as well, so you can
    sanity-check shapes/ranges right after deriving them, before moving to
    the next event.
    """
    for name, arr in [("ensemble_tp", ensemble_tp), ("ensemble_t2m", ensemble_t2m),
                       ("ensemble_olr", ensemble_olr)]:
        if arr.shape[-2:] != (N_LAT, N_LON):
            raise ValueError(
                f"{name} has spatial shape {arr.shape[-2:]}, expected "
                f"({N_LAT}, {N_LON}). Regrid to the project's 0.25° India "
                f"grid before calling this function — EnsembleState assumes "
                f"this grid is already matched, it does not regrid."
            )
        if arr.ndim != 4:
            raise ValueError(
                f"{name} has {arr.ndim} dims, expected 4: "
                f"(n_members, n_time, N_LAT, N_LON)."
            )

    if not event_cells:
        raise ValueError(
            f"event_cells is empty for {event_id}. calibrate_weights() "
            f"silently skips recall for events with zero affected cells "
            f"(see compute_recall's `if n_affected == 0: continue`) — an "
            f"empty list here would not raise an error, it would just "
            f"quietly not count. Confirm this is really what you intended."
        )

    state_data = {
        "ensemble_tp": ensemble_tp,
        "ensemble_t2m": ensemble_t2m,
        "ensemble_olr": ensemble_olr,
        "clim_spread": clim_spread,
        "land_mask": LAND_MASK,
    }
    ens = EnsembleState(state_data)

    spread_map = ens.compute_blended_spread()   # averaged over time steps
    roc_map = ens.rate_of_change()               # max |d(spread)/dt| over window

    gap_map = compute_observation_gap(observed_olr_ds, as_of)
    # compute_observation_gap returns a plain (N_LAT, N_LON) array with no
    # NaN — it caps at 168h for never-observed cells rather than masking.
    # spread_map/roc_map, by contrast, ARE NaN over ocean (EnsembleState
    # applies LAND_MASK). calibrate_weights' compute_recall() already
    # handles this correctly (`np.where(np.isnan(s_map), 0, s_map)` etc.),
    # so leave gap_map unmasked to match what that function expects.

    out_dir = Path(output_dir) / event_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "spread_map.npy", spread_map)
    np.save(out_dir / "roc_map.npy", roc_map)
    np.save(out_dir / "gap_map.npy", gap_map)
    np.save(out_dir / "event_cells.npy", np.array(event_cells, dtype=np.int32))

    meta = {
        "event_id": event_id,
        "as_of_utc": as_of.isoformat(),
        "n_affected_cells": len(event_cells),
        "n_ensemble_members": int(ensemble_tp.shape[0]),
        "spread_map_land_mean": float(np.nanmean(np.where(LAND_MASK, spread_map, np.nan))),
        "gap_map_mean_hours": float(gap_map.mean()),
        "roc_map_land_max": float(np.nanmax(np.where(LAND_MASK, roc_map, np.nan))),
        "generated_at_utc": datetime.utcnow().isoformat() + "Z"
        if not hasattr(datetime, "UTC") else datetime.now(datetime.UTC).isoformat(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[{event_id}] spread_map land-mean={meta['spread_map_land_mean']:.3f}  "
          f"gap_map mean={meta['gap_map_mean_hours']:.1f}h  "
          f"roc_map land-max={meta['roc_map_land_max']:.3f}  "
          f"affected_cells={meta['n_affected_cells']}")
    print(f"  Saved to {out_dir}/")

    return {
        "spread_map": spread_map,
        "roc_map": roc_map,
        "gap_map": gap_map,
        "event_cells": event_cells,
    }
