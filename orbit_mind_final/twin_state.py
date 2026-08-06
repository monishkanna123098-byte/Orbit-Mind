"""
twin_state.py — Persistent state object for ORBIT-MIND's digital twin.

WHY THIS EXISTS
---------------
ORBIT-MIND without TwinState is a pipeline: it runs, prints output, and
exits. Every run starts from zero knowledge. A digital twin is something
different: it has a persistent, queryable representation of what it
currently knows about the system it is modelling, and that representation
is updated incrementally as new observations and model outputs arrive.

TwinState is that representation. It holds the twin's current knowledge
of India's climate hazard state — OPS map, ensemble spread, observation
gaps, nowcast fields, all hazard layers — with a timestamp. It serializes
to disk between runs and reloads cleanly, so the twin's state survives
between pipeline executions.

WHAT MAKES IT A TWIN (AND WHAT DOESN'T YET)
--------------------------------------------
A full digital twin requires a feedback loop: the model makes a prediction,
an observation comes in, the model updates its confidence based on whether
it was right. TwinState implements the state container and the observation-
gap tracking (cells that haven't been observed recently accumulate high
obs_gap → high w2 → high OPS → satellite tasked → gap resets). That is a
partial loop. What is NOT yet implemented: verification of the nowcast
against incoming satellite observations and discrepancy-driven confidence
updating. That is the correct next step once GraphCast real-mode inference
is wired.

SERIALIZATION
-------------
TwinState saves to two files at a given path stem:
  <stem>.json  — metadata, scalar fields, ISO 8601 timestamp
  <stem>.npz   — all numpy array fields (float32, NaN over ocean)

Both files must be present to reload state. If either is missing, load()
returns a fresh TwinState rather than raising, so a first run always works.

USAGE
-----
    from twin_state import TwinState

    # First run — initialise fresh
    ts = TwinState()
    ts.update(
        ops_map=ops,
        ensemble_spread=spread,
        obs_gap=gap,
        nowcast_precip=precip,
        nowcast_uncertainty=uncertainty,
        nowcaster_mode="demo",
        data_sources={"ensemble": "NEPS-G synthetic", "IMD": "synthetic"},
    )
    ts.save("output/twin_state")
    print(ts.query())      # human-readable status

    # Next run — reload and update
    ts = TwinState.load("output/twin_state")
    ts.update(ops_map=new_ops, ...)
    ts.save("output/twin_state")
"""

import json
import os
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np

from data_pipeline import N_LAT, N_LON, LAND_MASK

# OPS threshold tiers for query() summary (must match NDMA colour-code convention)
_OPS_CRITICAL  = 0.70   # Red — immediate tasking priority
_OPS_ELEVATED  = 0.50   # Orange — elevated monitoring
# Below _OPS_ELEVATED → Normal

# Array field names stored in the .npz file.
_ARRAY_FIELDS = [
    "ops_map",
    "ensemble_spread",
    "obs_gap",
    "nowcast_precip",
    "nowcast_uncertainty",   # → w9 input
    "gsi_amplifier",
    "imd_map",
    "cwc_map",
    "glacial_map",
    "infra_map",
    "t2m",             # [ADDED] synthetic 2m temperature (deg C).
    "roc_map",         # [ADDED] rate-of-change term (w3 input).
    "deformation_flag",  # [ADDED] InSAR amplifier input. Previously not
                         # persisted at all — what_if_simulator.py's first
                         # version silently omitted it from its compute()
                         # call as a direct consequence, dropping the InSAR
                         # amplifier from every what-if scenario. Fixed by
                         # persisting it like every other OPS input, and by
                         # OPS_PRODUCTION_FIELDS/strict=True in
                         # ops_calculator.py, which is what actually caught
                         # this — not a manual review.

    # [ADDED — sector tracks, ORBIT-MIND 2.1] These four do NOT feed
    # OPSCalculator (see sector_data_pipeline.py module docstring for why:
    # mixing weeks-timescale drought/ocean signals into a formula tuned for
    # 4.5-minute rapid-scan tasking would be a timescale error, not an
    # improvement). They are independent twin knowledge tracks, each fed
    # by sector_data_pipeline.py and each consumed by its own output
    # (agri_advisory.py, water_resource_brief.py) at its own cadence.
    "drought_index",      # [0,1] rainfall-deficit proxy, NaN over ocean.
    "sst_anomaly",         # deg C, NaN over LAND (ocean-only field —
                            # the one array in this list where NaN marks
                            # land, not ocean; see query()'s ocean summary).
    "ocean_wind_stress",   # N/m^2, NaN over land — same convention as sst_anomaly.
    "reservoir_margin",    # [0,1] storage-margin risk, NaN over ocean.
]


class TwinState:
    """
    Persistent knowledge state for ORBIT-MIND's digital twin.

    Holds the twin's current understanding of India's climate hazard state.
    Queryable at any time: 'What does the twin know right now?'
    Serializes to JSON + npz for persistence between pipeline runs.

    Attributes
    ----------
    timestamp : datetime | None
        UTC time of last update. None if never updated.
    run_count : int
        Number of times the twin has been updated. Increments on each
        call to update(). Used to detect stale state.
    nowcaster_mode : str
        "demo" or "real" — reflects mode of nowcast_model.py used.
    data_sources : dict
        Free-form dict describing which data sources were live vs synthetic
        in the last update. Written to run_summary.json.

    Array fields (all (N_LAT, N_LON) float32, NaN over ocean):
    -----------------------------------------------------------
    ops_map              Final OPS map (9-term once w9 is active).
    ensemble_spread      Normalized ensemble spread from ensemble_state.py.
    obs_gap              Observation gap in hours per cell.
    nowcast_precip       6h precipitation nowcast from nowcast_model.py (mm).
    nowcast_uncertainty  Nowcast uncertainty normalized [0,1] → feeds w9.
    gsi_amplifier        GSI susceptibility weight per cell.
    imd_map              IMD warning tier weight per cell.
    cwc_map              CWC risk weight per cell.
    glacial_map          Glacial lake proximity weight per cell.
    infra_map            Downstream infrastructure risk weight per cell.

    Sector tracks (independent of OPS — see sector_data_pipeline.py):
    drought_index        [0,1] rainfall-deficit proxy, NaN over ocean.
    sst_anomaly          Ocean SST anomaly (deg C), NaN over LAND.
    ocean_wind_stress    Ocean wind stress (N/m^2), NaN over LAND.
    reservoir_margin     [0,1] reservoir storage-margin risk, NaN over ocean.
    seasonal_outlook     dict (not a grid) — IMD LRF tercile probabilities
                         by homogeneous region. Metadata, not an array field.
    """

    def __init__(self):
        self.timestamp:      Optional[datetime] = None
        self.run_count:      int                = 0
        self.nowcaster_mode: str                = "demo"
        self.data_sources:   Dict[str, Any]     = {}
        # [ADDED] Seasonal outlook is a small per-region dict (see
        # sector_data_pipeline.py::fetch_seasonal_outlook()), not a
        # (N_LAT,N_LON) grid — it belongs in the JSON metadata section,
        # not the npz array fields, the same way data_sources does.
        self.seasonal_outlook: Dict[str, Any]   = {}

        # Array fields — initialised to None; populated by update()
        for field in _ARRAY_FIELDS:
            setattr(self, field, None)

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, **kwargs) -> None:
        """
        Update twin state with new pipeline outputs.

        Any keyword argument matching an array field name or scalar field
        name is accepted. Unknown keys raise ValueError so silent typos
        are caught immediately.

        Increments run_count and sets timestamp to UTC now on every call.

        Example
        -------
        ts.update(
            ops_map=ops,
            ensemble_spread=spread,
            obs_gap=gap,
            nowcast_precip=precip,
            nowcast_uncertainty=unc,
            nowcaster_mode="demo",
            data_sources={"ensemble": "NEPS-G synthetic"},
        )
        """
        _valid_keys = set(_ARRAY_FIELDS) | {
            "nowcaster_mode", "data_sources", "run_count", "seasonal_outlook"
        }
        unknown = set(kwargs) - _valid_keys
        if unknown:
            raise ValueError(
                f"Unknown TwinState field(s): {unknown}. "
                f"Valid fields: {sorted(_valid_keys)}"
            )

        for key, value in kwargs.items():
            if key in _ARRAY_FIELDS and value is not None:
                arr = np.asarray(value, dtype=np.float32)
                if arr.shape != (N_LAT, N_LON):
                    raise ValueError(
                        f"TwinState.{key} must have shape ({N_LAT}, {N_LON}), "
                        f"got {arr.shape}"
                    )
                setattr(self, key, arr)
            else:
                setattr(self, key, value)

        self.timestamp = datetime.now(timezone.utc)
        self.run_count += 1

    # ── Serialization ─────────────────────────────────────────────────────────

    def save(self, path_stem: str) -> None:
        """
        Save twin state to <path_stem>.json and <path_stem>.npz.

        Both files must be present to reload. If the directory does not
        exist it is created.

        Parameters
        ----------
        path_stem : str
            File path without extension, e.g. "output/twin_state".
        """
        os.makedirs(os.path.dirname(path_stem) or ".", exist_ok=True)

        # ── JSON: metadata and scalar fields ──────────────────────────────
        meta = {
            "timestamp":      self.timestamp.isoformat() if self.timestamp else None,
            "run_count":      self.run_count,
            "nowcaster_mode": self.nowcaster_mode,
            "data_sources":   self.data_sources,
            "seasonal_outlook": self.seasonal_outlook,  # [ADDED]
            "array_fields_present": [
                f for f in _ARRAY_FIELDS if getattr(self, f) is not None
            ],
        }
        json_path = path_stem + ".json"
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        # ── NPZ: numpy array fields ────────────────────────────────────────
        arrays = {
            f: getattr(self, f)
            for f in _ARRAY_FIELDS
            if getattr(self, f) is not None
        }
        npz_path = path_stem + ".npz"
        if arrays:
            np.savez_compressed(npz_path, **arrays)

        print(f"[TwinState] Saved → {json_path}, {npz_path} "
              f"(run #{self.run_count}, {self.timestamp.isoformat()[:19]}Z)")

    @classmethod
    def load(cls, path_stem: str) -> "TwinState":
        """
        Load twin state from <path_stem>.json and <path_stem>.npz.

        Returns a fresh TwinState (not raises) if files are missing, so
        a first-run pipeline always works without pre-existing state.

        Parameters
        ----------
        path_stem : str
            File path without extension, e.g. "output/twin_state".
        """
        json_path = path_stem + ".json"
        npz_path  = path_stem + ".npz"

        ts = cls()

        if not os.path.exists(json_path):
            warnings.warn(
                f"[TwinState] {json_path} not found — starting fresh.",
                UserWarning, stacklevel=2,
            )
            return ts

        # ── Load metadata ──────────────────────────────────────────────────
        with open(json_path, encoding="utf-8") as fh:
            meta = json.load(fh)

        ts.run_count      = meta.get("run_count", 0)
        ts.nowcaster_mode = meta.get("nowcaster_mode", "demo")
        ts.data_sources   = meta.get("data_sources", {})
        ts.seasonal_outlook = meta.get("seasonal_outlook", {})  # [ADDED]
        raw_ts            = meta.get("timestamp")
        ts.timestamp      = datetime.fromisoformat(raw_ts) if raw_ts else None

        # ── Load arrays ────────────────────────────────────────────────────
        if os.path.exists(npz_path):
            data = np.load(npz_path, allow_pickle=False)
            for field in _ARRAY_FIELDS:
                if field in data:
                    setattr(ts, field, data[field].astype(np.float32))
        else:
            warnings.warn(
                f"[TwinState] {npz_path} not found — array fields empty.",
                UserWarning, stacklevel=2,
            )

        print(f"[TwinState] Loaded ← {json_path} "
              f"(run #{ts.run_count}, "
              f"{ts.timestamp.isoformat()[:19] + 'Z' if ts.timestamp else 'never'})")
        return ts

    # ── Query interface ───────────────────────────────────────────────────────

    def query(self) -> Dict[str, Any]:
        """
        Return a human-readable summary of the twin's current state.

        This is the answer to: 'What is India's climate hazard state right now?'
        Drives Panel -1 in visualize.py.

        Returns
        -------
        dict with keys:
            last_update        ISO 8601 string or 'never'
            run_count          int
            nowcaster_mode     'demo' or 'real'
            data_sources       dict from last update()
            cells_critical     int — OPS > 0.70 (Red)
            cells_elevated     int — OPS in (0.50, 0.70] (Orange)
            cells_normal       int — OPS ≤ 0.50 over land
            pct_critical       float — % of land cells at critical
            ops_max            float | None — highest OPS value anywhere
            ops_mean           float | None — mean OPS over land
            nowcast_precip_max float | None — peak 6h precip (mm)
            uncertainty_mean   float | None — mean w9 uncertainty over land
            obs_gap_max        float | None — longest unobserved gap (hours)
            stale              bool — True if last update > 6h ago
        """
        result: Dict[str, Any] = {
            "last_update":    self.timestamp.isoformat() if self.timestamp else "never",
            "run_count":      self.run_count,
            "nowcaster_mode": self.nowcaster_mode,
            "data_sources":   self.data_sources,
        }

        # Staleness check
        if self.timestamp:
            age_h = (datetime.now(timezone.utc) - self.timestamp).total_seconds() / 3600
            result["stale"] = age_h > 6.0
        else:
            result["stale"] = True

        # OPS summary
        if self.ops_map is not None:
            land_ops = self.ops_map[LAND_MASK]
            land_ops = land_ops[~np.isnan(land_ops)]
            n_land = len(land_ops)

            n_crit = int(np.sum(land_ops > _OPS_CRITICAL))
            n_elev = int(np.sum((land_ops > _OPS_ELEVATED) & (land_ops <= _OPS_CRITICAL)))
            n_norm = int(np.sum(land_ops <= _OPS_ELEVATED))

            result.update({
                "cells_critical": n_crit,
                "cells_elevated": n_elev,
                "cells_normal":   n_norm,
                "pct_critical":   round(100.0 * n_crit / n_land, 1) if n_land else 0.0,
                "ops_max":        round(float(land_ops.max()), 4) if n_land else None,
                "ops_mean":       round(float(land_ops.mean()), 4) if n_land else None,
            })
        else:
            result.update({
                "cells_critical": 0, "cells_elevated": 0, "cells_normal": 0,
                "pct_critical": 0.0, "ops_max": None, "ops_mean": None,
            })

        # Temperature summary [ADDED]
        if self.t2m is not None:
            land_t2m = self.t2m[LAND_MASK]
            land_t2m = land_t2m[~np.isnan(land_t2m)]
            result["t2m_mean_c"] = round(float(land_t2m.mean()), 2) if len(land_t2m) else None
            result["t2m_max_c"]  = round(float(land_t2m.max()), 2) if len(land_t2m) else None
        else:
            result["t2m_mean_c"] = None
            result["t2m_max_c"]  = None

        # Drought summary [ADDED]
        if self.drought_index is not None:
            land_d = self.drought_index[LAND_MASK]
            land_d = land_d[~np.isnan(land_d)]
            result["drought_index_mean"] = round(float(land_d.mean()), 4) if land_d.size else None
            result["drought_cells_severe"] = int(np.sum(land_d >= 0.65)) if land_d.size else 0
        else:
            result["drought_index_mean"] = None
            result["drought_cells_severe"] = 0

        # Ocean summary [ADDED] — NaN marks LAND for these two fields (the
        # opposite convention from every other array field here), because
        # they describe ocean state, not land hazard.
        if self.sst_anomaly is not None:
            ocean_sst = self.sst_anomaly[~LAND_MASK]
            ocean_sst = ocean_sst[~np.isnan(ocean_sst)]
            result["sst_anomaly_mean_c"] = round(float(ocean_sst.mean()), 3) if ocean_sst.size else None
        else:
            result["sst_anomaly_mean_c"] = None

        # Reservoir summary [ADDED]
        if self.reservoir_margin is not None:
            land_r = self.reservoir_margin[LAND_MASK]
            land_r = land_r[~np.isnan(land_r)]
            result["reservoir_margin_max"] = round(float(land_r.max()), 4) if land_r.size else None
        else:
            result["reservoir_margin_max"] = None

        result["seasonal_outlook"] = self.seasonal_outlook  # [ADDED]

        # Nowcast summary
        if self.nowcast_precip is not None:
            land_p = self.nowcast_precip[LAND_MASK]
            land_p = land_p[~np.isnan(land_p)]
            result["nowcast_precip_max"] = round(float(land_p.max()), 1) if land_p.size else None
        else:
            result["nowcast_precip_max"] = None

        # Uncertainty (w9) summary
        if self.nowcast_uncertainty is not None:
            land_u = self.nowcast_uncertainty[LAND_MASK]
            land_u = land_u[~np.isnan(land_u)]
            result["uncertainty_mean"] = round(float(land_u.mean()), 4) if land_u.size else None
        else:
            result["uncertainty_mean"] = None

        # Observation gap summary
        if self.obs_gap is not None:
            land_g = self.obs_gap[LAND_MASK]
            land_g = land_g[~np.isnan(land_g)]
            result["obs_gap_max"] = round(float(land_g.max()), 1) if land_g.size else None
        else:
            result["obs_gap_max"] = None

        return result

    def __repr__(self) -> str:
        ts_str = self.timestamp.isoformat()[:19] + "Z" if self.timestamp else "never"
        n_arrays = sum(1 for f in _ARRAY_FIELDS if getattr(self, f) is not None)
        return (
            f"TwinState(run=#{self.run_count}, updated={ts_str}, "
            f"mode={self.nowcaster_mode!r}, arrays={n_arrays}/{len(_ARRAY_FIELDS)})"
        )
