"""
scan_sector_optimizer.py — INSAT-3DR/3DS GEO rapid-scan sector optimizer.

This is the PRIMARY output module of ORBIT-MIND — the most operationally
immediate capability and the one with the clearest gap in existing systems.

THE GAP THIS CLOSES:
  IMD forecasters currently request INSAT-3DR/3DS rapid-scan mode by
  phoning or emailing ISRO's Space Applications Centre. The decision is
  based on first-guess NWP and forecaster intuition. There is no
  automated decision loop from ensemble uncertainty to scan scheduling.
  ORBIT-MIND closes this gap.

WHY GEO AND NOT LEO:
  INSAT-3DR/3DS is geostationary. It does not orbit. It can change its
  scan sector in 4.5 minutes. Cartosat-3 revisit is 4 days at nadir.
  For disaster early warning, a 4.5-minute response beats a 4-day cycle
  by a factor of 1,440. The LEO tasking list (coverage_optimizer.py)
  remains as a secondary output for high-resolution imaging after events.

WHY THIS IS NOVEL VS THORPEX:
  THORPEX targeted polar-orbiting satellites and aircraft where observation
  targets are chosen days in advance. Automating a real-time GEO scan-sector
  decision based on ensemble uncertainty has not been published or deployed
  anywhere. Additionally, THORPEX optimised for NWP forecast RMSE; the OPS
  formula here optimises for life-safety value — different objective, different
  optimal solution.

HUMAN AUTHORITY:
  ORBIT-MIND recommends. IMD forecasters decide. Always.
  The system generates a pre-drafted rapid-scan request for the duty
  forecaster's review. No satellite or sensor is commanded autonomously.
  This is stated explicitly in every output this module produces.

Usage:
    from scan_sector_optimizer import ScanSectorOptimizer, RapidScanHistory

    history = RapidScanHistory()
    optimizer = ScanSectorOptimizer(ops_map, history)
    sectors = optimizer.select_sectors()
    print(optimizer.build_human_request(sectors))
"""

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    from scipy.optimize import milp, LinearConstraint, Bounds
    MILP_AVAILABLE = True
except ImportError:
    MILP_AVAILABLE = False

from data_pipeline import LATS, LONS, N_LAT, N_LON, LAND_MASK

# ---------------------------------------------------------------------------
# INSAT-3DR/3DS operational parameters
# These are from published IMD and SAC documentation.
# Exact operational parameters may differ — IMD's internal specifications
# are not fully publicly released. State this if asked.
# ---------------------------------------------------------------------------

INSAT_3DR_PARAMS = {
    "name": "INSAT-3DR",
    "longitude_deg": 74.0,        # Parked at 74°E
    "latitude_deg": 0.0,           # Geostationary — equatorial
    "rapid_scan_max_sectors": 3,   # Maximum simultaneous rapid-scan sectors
    "sector_size_deg": 5.0,        # Each sector ≈ 5° × 5°
    "rapid_scan_cadence_min": 4.5, # Full imaging cycle when rapid-scan active
    "full_disk_cadence_min": 30,   # Normal full-disk cadence
}

INSAT_3DS_PARAMS = {
    "name": "INSAT-3DS",
    "longitude_deg": 82.0,         # Parked at 82°E (launched Feb 2024)
    "latitude_deg": 0.0,
    "rapid_scan_max_sectors": 3,
    "sector_size_deg": 5.0,
    "rapid_scan_cadence_min": 4.5,
    "full_disk_cadence_min": 30,
}

# Use both — dual coverage recommendation
ACTIVE_GEO_SATELLITES = [INSAT_3DR_PARAMS, INSAT_3DS_PARAMS]

# Sector grid parameters
SECTOR_SIZE_DEG = 5.0
SECTOR_STRIDE_DEG = 2.5   # Overlapping grid: adjacent sectors share 50% area
MIN_SECTOR_SEPARATION_DEG = 2.5  # Minimum centre-to-centre distance between selected sectors

# OPS urgency thresholds
URGENCY_CRITICAL = 0.75
URGENCY_HIGH = 0.55
URGENCY_MEDIUM = 0.38


# ---------------------------------------------------------------------------
# RapidScanHistory — tracks when each cell was last rapid-scanned
# ---------------------------------------------------------------------------

class RapidScanHistory:
    """
    Tracks when each 0.25° grid cell last received INSAT-3DR/3DS rapid-scan
    coverage. Drives the TimeSinceLastRapidScan term in the OPS formula.

    Distinct from the general observation gap (MOSDAC OLR) because:
    - Rapid-scan provides 4.5-minute cadence — different from 30-min full disk
    - We specifically track enhanced monitoring events, not all observations
    - A cell with full-disk coverage 1h ago but no rapid-scan in 48h should
      still score high on the observation-gap term

    State persists across 6-hourly OPS cycles via save()/load().
    """

    MAX_GAP_HOURS = 168.0  # 7 days cap

    def __init__(self):
        # Initialize to -inf: no rapid scans recorded anywhere yet
        # → maximum gap term everywhere on first run
        self._last_scan_ts = np.full((N_LAT, N_LON), fill_value=-np.inf,
                                     dtype=np.float64)

    def record_scan(self, lat_center: float, lon_center: float,
                    sector_size_deg: float, timestamp: datetime):
        """
        Record that a rapid scan covered a sector at a given time.
        Call this when IMD confirms a recommended scan was executed.

        In the hackathon demo: call this manually for the Sikkim replay
        to show the gap-term evolving as scans are (hypothetically) executed.
        """
        t = timestamp.timestamp()
        half = sector_size_deg / 2

        lat_i_min = max(0, int((lat_center - half - LATS[0]) / 0.25))
        lat_i_max = min(N_LAT, int((lat_center + half - LATS[0]) / 0.25) + 1)
        lon_i_min = max(0, int((lon_center - half - LONS[0]) / 0.25))
        lon_i_max = min(N_LON, int((lon_center + half - LONS[0]) / 0.25) + 1)

        self._last_scan_ts[lat_i_min:lat_i_max, lon_i_min:lon_i_max] = t

    def hours_since_scan(self, now: datetime) -> np.ndarray:
        """
        Return (N_LAT, N_LON) array: hours since last rapid scan per cell.
        Capped at MAX_GAP_HOURS. Returns floats in [0, 168].
        """
        now_ts = now.timestamp()
        max_gap_s = self.MAX_GAP_HOURS * 3600.0   # 168 h → seconds; same unit as timestamps
        with np.errstate(invalid="ignore"):
            delta_s = now_ts - self._last_scan_ts
        # Cells never scanned are initialised to -inf, making delta_s = +inf.
        # Replace those with the cap value so downstream clip() handles them cleanly.
        delta_s = np.where(np.isinf(self._last_scan_ts), max_gap_s, delta_s)
        hours = np.clip(delta_s / 3600.0, 0.0, self.MAX_GAP_HOURS)
        return hours.astype(np.float32)

    def save(self, path: str):
        np.save(path, self._last_scan_ts)
        print(f"RapidScanHistory saved to {path}")

    def load(self, path: str):
        p = Path(path)
        if p.exists():
            self._last_scan_ts = np.load(str(p))
            print(f"RapidScanHistory loaded from {path}")
        else:
            print(f"No scan history at {path}. Starting fresh (all gaps = max).")


# ---------------------------------------------------------------------------
# Sector grid generation
# ---------------------------------------------------------------------------

def generate_candidate_sectors(
    lat_min: float = 7.0,
    lat_max: float = 37.0,
    lon_min: float = 67.0,
    lon_max: float = 98.0,
    sector_size: float = SECTOR_SIZE_DEG,
    stride: float = SECTOR_STRIDE_DEG,
) -> List[Tuple[float, float]]:
    """
    Generate all overlapping 5°×5° sector centres covering India.

    Stride < sector_size creates overlap: adjacent sector centres are 2.5°
    apart so their 5°×5° footprints share 50% area. This ensures no region
    falls into a gap between sectors and gives the optimizer finer spatial
    control than a non-overlapping grid.

    Returns list of (lat_center, lon_center) tuples.
    """
    centers = []
    half = sector_size / 2
    lat = lat_min + half
    while lat <= lat_max - half + 0.01:
        lon = lon_min + half
        while lon <= lon_max - half + 0.01:
            centers.append((round(lat, 2), round(lon, 2)))
            lon += stride
        lat += stride
    return centers


def sector_ops_stats(
    ops_map: np.ndarray,
    lat_c: float,
    lon_c: float,
    sector_size: float = SECTOR_SIZE_DEG,
) -> Tuple[float, float, int]:
    """
    Compute (mean_ops, max_ops, n_land_cells) for a candidate sector.
    Returns (0.0, 0.0, 0) for fully-ocean sectors.
    """
    half = sector_size / 2
    li_min = max(0, int((lat_c - half - LATS[0]) / 0.25))
    li_max = min(N_LAT, int((lat_c + half - LATS[0]) / 0.25) + 1)
    lj_min = max(0, int((lon_c - half - LONS[0]) / 0.25))
    lj_max = min(N_LON, int((lon_c + half - LONS[0]) / 0.25) + 1)

    if li_min >= li_max or lj_min >= lj_max:
        return 0.0, 0.0, 0

    sub_ops = ops_map[li_min:li_max, lj_min:lj_max]
    sub_land = LAND_MASK[li_min:li_max, lj_min:lj_max]

    land_ops = sub_ops[sub_land & ~np.isnan(sub_ops)]
    if land_ops.size == 0:
        return 0.0, 0.0, 0

    return float(land_ops.mean()), float(land_ops.max()), int(land_ops.size)


def classify_urgency(mean_ops: float, max_ops: float) -> str:
    """
    Classify sector urgency. Used consistently in dashboard and outputs.
    """
    if max_ops >= URGENCY_CRITICAL:
        return "CRITICAL"
    elif mean_ops >= URGENCY_HIGH:
        return "HIGH"
    elif mean_ops >= URGENCY_MEDIUM:
        return "MEDIUM"
    else:
        return "LOW"


def build_sector_justification(
    lat_c: float, lon_c: float, mean_ops: float, max_ops: float,
    ops_attribution: Optional[dict] = None,
    sector_size: float = SECTOR_SIZE_DEG,
) -> str:
    """
    Build a one-sentence human-readable justification for a sector recommendation.

    If ops_attribution is provided, names the dominant OPS driver averaged
    over the sector's land cells. ops_attribution must use the schema
    OPSCalculator.compute(..., return_attribution=True) actually returns:
    each value is a full (N_LAT, N_LON) grid keyed by
    "w1_spread", "w2_gap", "w3_roc", "w4_pop", "w5_imd", "w6_cwc",
    "w7_glacial", "w8_infra" (plus the two amplifier factors, not used
    here since amplifiers boost an existing driver rather than being one).
    """
    urgency = classify_urgency(mean_ops, max_ops)

    driver_str = ""
    if ops_attribution:
        half = sector_size / 2
        li_min = max(0, int((lat_c - half - LATS[0]) / 0.25))
        li_max = min(N_LAT, int((lat_c + half - LATS[0]) / 0.25) + 1)
        lj_min = max(0, int((lon_c - half - LONS[0]) / 0.25))
        lj_max = min(N_LON, int((lon_c + half - LONS[0]) / 0.25) + 1)

        DRIVER_LABELS = {
            "w1_spread":  "ensemble forecast spread",
            "w2_gap":     "observation gap",
            "w3_roc":     "rapidly changing forecast",
            "w4_pop":     "population exposure",
            "w5_imd":     "IMD warning",
            "w6_cwc":     "CWC river stage",
            "w7_glacial": "glacial lake proximity",
            "w8_infra":   "downstream infrastructure risk",
        }

        means = {}
        for key, label in DRIVER_LABELS.items():
            grid = ops_attribution.get(key)
            if grid is None or li_min >= li_max or lj_min >= lj_max:
                continue
            sub = grid[li_min:li_max, lj_min:lj_max]
            valid = sub[~np.isnan(sub)]
            if valid.size > 0:
                means[label] = float(valid.mean())

        if means:
            top_driver = max(means, key=means.get)
            driver_str = f" Primary driver: {top_driver} (contributes {means[top_driver]:.3f} of OPS)."

    return (
        f"{urgency} priority. Mean OPS {mean_ops:.3f}, peak {max_ops:.3f} "
        f"over sector centred {lat_c:.1f}°N {lon_c:.1f}°E.{driver_str}"
    )


# ---------------------------------------------------------------------------
# MILP and greedy solvers
# ---------------------------------------------------------------------------

def milp_select_sectors(
    scored_sectors: List[dict],
    max_sectors: int = 3,
    min_sep_deg: float = MIN_SECTOR_SEPARATION_DEG,
) -> List[dict]:
    """
    Mixed Integer Linear Programme to select up to max_sectors sectors,
    maximizing total mean OPS, subject to:
      - At most max_sectors sectors selected
      - No two selected sectors are closer than min_sep_deg centre-to-centre
        (avoids wasting rapid-scan capacity on overlapping coverage)

    Falls back to greedy_select_sectors() if:
      - scipy.optimize.milp is unavailable (scipy < 1.8.0)
      - MILP does not converge within time limit
    """
    if not MILP_AVAILABLE:
        print("WARNING: scipy.optimize.milp unavailable. Using greedy fallback.")
        return greedy_select_sectors(scored_sectors, max_sectors, min_sep_deg)

    n = len(scored_sectors)
    if n == 0:
        return []
    if n <= max_sectors:
        # Trivial case: fewer candidates than budget — take all
        return scored_sectors

    scores = np.array([s["mean_ops"] for s in scored_sectors])
    c = -scores  # milp minimizes; negate to maximize

    # --- Constraint 1: at most max_sectors selected ---
    A_count = np.ones((1, n))
    b_count_lo = np.full(1, -np.inf)
    b_count_hi = np.array([float(max_sectors)])

    # --- Constraint 2: no two selected sectors closer than min_sep_deg ---
    overlap_A_rows, overlap_b_hi = [], []
    for i in range(n):
        for j in range(i + 1, n):
            lat_i, lon_i = scored_sectors[i]["lat_c"], scored_sectors[i]["lon_c"]
            lat_j, lon_j = scored_sectors[j]["lat_c"], scored_sectors[j]["lon_c"]
            dist = math.sqrt((lat_i - lat_j) ** 2 + (lon_i - lon_j) ** 2)
            if dist < min_sep_deg:
                row = np.zeros(n)
                row[i] = 1.0
                row[j] = 1.0
                overlap_A_rows.append(row)
                overlap_b_hi.append(1.0)

    if overlap_A_rows:
        A_all = np.vstack([A_count, np.array(overlap_A_rows)])
        b_lo_all = np.full(len(overlap_b_hi) + 1, -np.inf)
        b_hi_all = np.concatenate([b_count_hi, np.array(overlap_b_hi)])
    else:
        A_all = A_count
        b_lo_all = b_count_lo
        b_hi_all = b_count_hi

    constraints = LinearConstraint(A_all, b_lo_all, b_hi_all)
    bounds = Bounds(lb=0.0, ub=1.0)
    integrality = np.ones(n)  # all variables binary

    result = milp(c, constraints=constraints, integrality=integrality, bounds=bounds)

    if result.success:
        selected_idx = np.where(result.x >= 0.5)[0].tolist()
        return [scored_sectors[i] for i in selected_idx]
    else:
        print(f"WARNING: MILP did not converge ({result.message}). "
              f"Using greedy fallback.")
        return greedy_select_sectors(scored_sectors, max_sectors, min_sep_deg)


def greedy_select_sectors(
    scored_sectors: List[dict],
    max_sectors: int = 3,
    min_sep_deg: float = MIN_SECTOR_SEPARATION_DEG,
) -> List[dict]:
    """
    Greedy fallback: select sectors in descending OPS order, skipping any
    candidate that is too close to an already-selected sector.

    Always produces a valid result. O(n²) — acceptable for India sector grid
    (approximately 200–400 candidate sectors at 2.5° stride).
    """
    sorted_s = sorted(scored_sectors, key=lambda s: -s["mean_ops"])
    selected = []
    for candidate in sorted_s:
        if len(selected) >= max_sectors:
            break
        too_close = any(
            math.sqrt((candidate["lat_c"] - sel["lat_c"]) ** 2 +
                      (candidate["lon_c"] - sel["lon_c"]) ** 2) < min_sep_deg
            for sel in selected
        )
        if not too_close:
            selected.append(candidate)
    return selected


# ---------------------------------------------------------------------------
# Main optimizer class
# ---------------------------------------------------------------------------

class ScanSectorOptimizer:
    """
    Selects up to 3 INSAT-3DR/3DS rapid-scan sectors that maximize total
    OPS covered, subject to GEO satellite operational constraints.

    Primary output: human-readable rapid-scan request for IMD duty forecaster.
    Secondary output: structured JSON for dashboard and logging.

    IMPORTANT: This class produces recommendations for human review.
    It does not command any satellite autonomously.
    """

    def __init__(
        self,
        ops_map: np.ndarray,
        history: Optional[RapidScanHistory] = None,
        ops_attribution: Optional[dict] = None,
        max_sectors: int = 3,
        solver: str = "milp",   # "milp" or "greedy"
    ):
        self.ops = ops_map
        self.history = history or RapidScanHistory()
        self.attribution = ops_attribution
        self.max_sectors = max_sectors
        self.solver = solver

        # Pre-score all candidate sectors
        self._candidates = self._score_candidates()

    def _score_candidates(self) -> List[dict]:
        """Score all 5°×5° candidate sectors over India."""
        centers = generate_candidate_sectors()
        scored = []
        for lat_c, lon_c in centers:
            mean_ops, max_ops, n_cells = sector_ops_stats(self.ops, lat_c, lon_c)
            if n_cells == 0 or mean_ops < 0.01:
                continue
            scored.append({
                "lat_c": lat_c,
                "lon_c": lon_c,
                "mean_ops": mean_ops,
                "max_ops": max_ops,
                "n_land_cells": n_cells,
                "urgency": classify_urgency(mean_ops, max_ops),
                "justification": build_sector_justification(
                    lat_c, lon_c, mean_ops, max_ops, self.attribution
                ),
                "sector_size_deg": SECTOR_SIZE_DEG,
            })
        # Sort descending by mean OPS before passing to solver
        scored.sort(key=lambda s: -s["mean_ops"])
        return scored

    def select_sectors(self) -> List[dict]:
        """
        Run the configured solver and return selected sectors,
        sorted by mean OPS descending.
        """
        if not self._candidates:
            return []

        if self.solver == "milp":
            selected = milp_select_sectors(
                self._candidates, self.max_sectors
            )
        else:
            selected = greedy_select_sectors(
                self._candidates, self.max_sectors
            )

        selected.sort(key=lambda s: -s["mean_ops"])
        for i, s in enumerate(selected):
            s["rank"] = i + 1
        return selected

    def build_human_request(
        self,
        selected_sectors: List[dict],
        timestamp: Optional[datetime] = None,
        satellite: str = "INSAT-3DR/3DS",
    ) -> str:
        """
        Generate a pre-drafted rapid-scan request for the IMD duty forecaster.

        The forecaster receives this text, reviews it, and sends it to ISRO's
        Space Applications Centre if they agree with the recommendation.
        The forecaster is NEVER bypassed — this is a decision-support output.

        Format based on standard IMD-ISRO rapid-scan communication protocol.
        """
        ts = timestamp or datetime.now(timezone.utc).replace(tzinfo=None)
        end_ts = ts + timedelta(hours=6)

        if not selected_sectors:
            return (
                f"ORBIT-MIND RAPID-SCAN ASSESSMENT — {ts.strftime('%Y-%m-%d %H:%M UTC')}\n"
                f"No sectors meet the recommendation threshold at this time.\n"
                f"Next OPS update: {end_ts.strftime('%H:%M UTC')}"
            )

        lines = [
            "=" * 65,
            f"  {satellite} RAPID-SCAN REQUEST",
            f"  Generated: {ts.strftime('%Y-%m-%d %H:%M UTC')}",
            f"  Valid for: {ts.strftime('%H:%M')}–{end_ts.strftime('%H:%M UTC')}",
            f"  Source: ORBIT-MIND ensemble uncertainty analysis",
            "=" * 65,
            "",
            "  ⚠️  DECISION SUPPORT ONLY — HUMAN AUTHORITY RETAINED",
            "  Review before forwarding. Forecaster discretion applies.",
            "",
            f"  REQUESTED SECTORS ({len(selected_sectors)} of "
            f"{INSAT_3DR_PARAMS['rapid_scan_max_sectors']} available):",
        ]

        for s in selected_sectors:
            lat_c, lon_c = s["lat_c"], s["lon_c"]
            half = s["sector_size_deg"] / 2
            lines += [
                "",
                f"  ── Sector {s['rank']} [{s['urgency']}] ──────────────────────",
                f"     Centre:    {lat_c:.2f}°N, {lon_c:.2f}°E",
                f"     Bounds:    {lat_c-half:.1f}°–{lat_c+half:.1f}°N, "
                f"{lon_c-half:.1f}°–{lon_c+half:.1f}°E",
                f"     OPS:       mean={s['mean_ops']:.3f}, peak={s['max_ops']:.3f}",
                f"     Reason:    {s['justification']}",
            ]

        lines += [
            "",
            "=" * 65,
            "  TECHNICAL NOTES:",
            f"  Cadence:  {INSAT_3DR_PARAMS['rapid_scan_cadence_min']} min "
            f"(vs {INSAT_3DR_PARAMS['full_disk_cadence_min']} min normal)",
            "  Duration: Recommend activating for 6 hours or until",
            "            OPS drops below MEDIUM threshold.",
            "  Ensemble: NEPS-G + GEFS 44-member grand ensemble.",
            "            OPS includes: IMD warning tier, CWC river stage,",
            "            glacial lake proximity, infra risk, population.",
            "",
            "  This recommendation was generated automatically.",
            "  Human forecaster retains full decision authority on",
            "  whether to activate rapid scan.",
            "=" * 65,
        ]

        return "\n".join(lines)

    def to_json(self, selected_sectors: List[dict],
                timestamp: Optional[datetime] = None) -> dict:
        """Return structured dict suitable for logging and dashboard display."""
        ts = timestamp or datetime.now(timezone.utc).replace(tzinfo=None)
        return {
            "timestamp_utc": ts.isoformat(),
            "n_sectors_recommended": len(selected_sectors),
            "max_sectors_available": self.max_sectors,
            "solver_used": self.solver,
            "sectors": selected_sectors,
            "human_authority_note": (
                "This is a decision-support recommendation. "
                "Human forecaster retains full authority on scan activation."
            ),
        }


# ---------------------------------------------------------------------------
# Synthetic demo runner (for demo_synthetic.py and run_pipeline.py)
# ---------------------------------------------------------------------------

def run_demo_scan_optimization(
    ops_map: np.ndarray,
    timestamp: Optional[datetime] = None,
    solver: str = "milp",
    ops_attribution: Optional[dict] = None,
) -> dict:
    """
    Run a complete scan optimization cycle and return all outputs.
    Called by run_pipeline.py and demo_synthetic.py.

    Args:
        ops_map:         (N_LAT, N_LON) OPS array from OPSCalculator.compute().
        timestamp:        defaults to now (UTC).
        solver:           "milp" or "greedy".
        ops_attribution:  optional dict from OPSCalculator.compute(...,
                          return_attribution=True). When provided, each
                          sector's justification names the dominant OPS
                          driver (e.g. "Primary driver: IMD warning.")
                          instead of just reporting the OPS number.

    Returns:
        {
            "selected_sectors": list of sector dicts,
            "human_request":    str — the pre-drafted request text,
            "json_output":      dict — structured output for logging,
            "n_candidates":     int — total candidate sectors evaluated,
        }
    """
    ts = timestamp or datetime.now(timezone.utc).replace(tzinfo=None)
    history = RapidScanHistory()
    optimizer = ScanSectorOptimizer(ops_map, history=history,
                                    ops_attribution=ops_attribution, solver=solver)
    sectors = optimizer.select_sectors()
    return {
        "selected_sectors": sectors,
        "human_request": optimizer.build_human_request(sectors, ts),
        "json_output": optimizer.to_json(sectors, ts),
        "n_candidates": len(optimizer._candidates),
    }
