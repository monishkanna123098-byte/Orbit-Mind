"""
ops_calculator.py — Observation Priority Score computation and weight calibration.

ORBIT-MIND 2.0: the OPS is now a NINE-term weighted sum, plus two
multiplicative amplifiers, per grid cell:

    base(cell, t) = w1 × NormEnsembleSpread(cell, t)
                  + w2 × DecayedObservationGap(cell, t)
                  + w3 × RateOfChange(cell, t)
                  + w4 × PopulationExposureWeight(cell)
                  + w5 × IMDWarningWeight(cell, t)        [Improvement 2]
                  + w6 × CWCRiskWeight(cell, t)           [Improvement 3]
                  + w7 × GlacialLakeProximity(cell)       [friend's version]
                  + w8 × DownstreamInfraRisk(cell)        [friend's version]
                  + w9 × NowcastEnsembleDisagreement(cell, t)  [AI term]

    OPS(cell, t) = base(cell, t)
                 × (1 + GSISusceptibilityAmplifier(cell))     [Improvement 4]
                 × (1 + 0.4 × NISARDeformationFlag(cell))     [Improvement 1]
                 , clipped to [0, 1]

w9 CALIBRATION STATUS: PROVISIONAL. w9=0.07 is a literature-informed
default pending validation that high NowcastEnsembleDisagreement cells
actually correspond to forecast busts on held-out historical events. When
nowcast_uncertainty=None (demo mode or GraphCast not yet wired), the w9
term contributes 0 and the effective OPS is driven by w1-w8 only.

Why clip after the amplifiers: base(cell,t) is already bounded to [0,1]
(weights sum to 1, each term in [0,1]). The two amplifiers can push a
high-base cell above 1.0 (max possible: 1.0 × 1.30 × 1.40 = 1.82) — that's
the intended behavior (a deforming, Very-High-susceptibility slope under
high ensemble spread SHOULD outrank everything else), but OPS is used
throughout the rest of the codebase (coverage_optimizer ranking,
top_cells(), the [0,1] dashboard color scale) as a bounded score. Clipping
to 1.0 preserves that contract: amplification means "this cell saturates
the priority scale," not "priority can exceed 100%." A base score of 0
still amplifies to 0 — the amplifiers boost existing signal, they don't
manufacture it.

w1-w9 have not been calibrated against real events as of this writing
— all nine currently run on DEFAULT_WEIGHTS below (reasoned defaults, not
fitted values). calibrate_weights() implements a leave-one-out grid search
for w1-w6 and is tested end-to-end against synthetic data (see
demo_synthetic.py), but has not been run against real history: that
requires manually pulling each of the 12 documented 2018-2023 events'
NEPS-G/GEFS spread and IMD-affected-district data from TIGGE/NDMA archives
first (see calibrate_weights() docstring, "Pre-computation required"),
which has not been done. w5/w6 additionally need archived IMD warning tier
and CWC gauge level at T-24h for those same 12 events — also not
collected. w7-w9 have no fitting procedure at all; see DEFAULT_WEIGHTS
comment below. project_status.py::get_status() reports the current,
verifiable state of all of this — read that instead of this paragraph if
the two ever disagree, and fix this paragraph to match. Do NOT present
uncalibrated weights as validated in front of judges; say "default,
pending calibration" out loud.

Key design decisions (unchanged from 1.0):
  - All eight base terms are normalized to [0, 1] before weighting.
  - Population exposure is an IMPACT weight, not a physics weight (state this).
  - The gap decay uses exponential saturation, not linear — chronic cloud-cover
    cells should not dominate the gap term (RISAT-1A/NISAR SAR handles those).
  - Calibration uses grid search (see calibrate_weights() docstring — an
    earlier version of this docstring claimed LP; that was wrong, the
    recall objective is a non-differentiable step function).

Usage:
    from ops_calculator import OPSCalculator, calibrate_weights

    # Load calibrated weights (pre-computed before hackathon)
    calc = OPSCalculator(weights_path='calibrated_weights.json')

    # Compute OPS grid (eight-term + amplifiers)
    ops_map = calc.compute(spread_map, obs_gap, roc_map,
                            imd_map=imd_grid, cwc_map=cwc_grid,
                            gsi_amplifier=gsi_grid, deformation_flag=defo_flag,
                            glacial_map=glacial_grid, infra_map=infra_grid)

    # Backward compatible: omit new args for old 4-term behavior (all default to 0)
    ops_map = calc.compute(spread_map, obs_gap, roc_map)
"""

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import linprog

from data_pipeline import LATS, LONS, N_LAT, N_LON, LAND_MASK


# ---------------------------------------------------------------------------
# Population exposure weight (static)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Priority Zone Floors — named high-risk zones that should never get
# OPS below their floor value, regardless of ensemble state.
# Add zones here as new GLOF or disaster hotspots are identified.
# ---------------------------------------------------------------------------

# [ADDED] Field-completeness contract for "production" (non-test) call sites.
#
# WHY THIS EXISTS: as of this addition, four independent call sites across
# three files had each hand-listed the same 7 optional compute() kwargs, and
# grep confirms real drift between them — validate.py silently dropped
# nowcast_uncertainty in one function and BOTH deformation_flag and
# nowcast_uncertainty in another, and what_if_simulator.py silently dropped
# deformation_flag. None of these were caught by reading the code; they were
# only found by building this list and checking every call site against it.
# compute()'s permissive "None -> term contributes 0" behavior is CORRECT
# for demo_synthetic.py's unit tests, which intentionally probe partial
# input. It is WRONG, silently, for a call site that means to compute the
# real, full-fidelity OPS score. Nothing previously distinguished the two.
#
# Usage: production call sites pass strict=True to compute(). Test call
# sites that intentionally test partial-input behavior leave strict=False
# (the default) and are unaffected.
OPS_PRODUCTION_FIELDS = (
    "imd_map", "cwc_map", "gsi_amplifier", "deformation_flag",
    "glacial_map", "infra_map", "nowcast_uncertainty",
)


PRIORITY_ZONES = [
    {
        "name":        "Teesta-Lhonak GLOF corridor",
        "lat_center":  27.6,
        "lon_center":  88.5,
        "radius_deg":  1.5,
        # 0.28, not 0.45: the previous value of 0.45 was the Wayanad floor
        # bug reproduced in a different zone — verified numerically. Under
        # realistic Teesta-Lhonak inputs (GSI Very High, South Lhonak
        # glacial proximity=0.85, moderate ensemble spread), the computed
        # OPS is approximately: No-warning=0.269, Yellow=0.339, Orange=0.410,
        # Red=0.503. A floor of 0.45 collapsed No-warning, Yellow, AND
        # Orange to the identical 0.45 value, erasing three of the four IMD
        # tier signals. At 0.28, the floor sits just above the quiet-day
        # baseline (~0.269) while allowing Yellow (0.339), Orange (0.410),
        # and Red (0.503) to produce proper differentiation.
        # See test_teesta_floor_red_exceeds_orange() in demo_synthetic.py.
        "ops_floor":   0.28,
        "reason":      "NDMA-flagged GLOF zone; South Lhonak lake Oct 2023 GLOF precedent",
    },
    {
        "name":        "Western Ghats landslide belt (Wayanad zone)",
        "lat_center":  11.5,
        "lon_center":  76.5,
        "radius_deg":  2.0,
        # 0.25, not 0.40: deliberately set BELOW the OPS an active IMD
        # Orange/Red alert produces here (~0.30 / ~0.40 respectively, after
        # the GSI Very-High amplifier) so the floor elevates the genuinely
        # quiet baseline (~0.16, no warning) without swallowing the IMD-tier
        # differentiation that is the actual point of having w5 at all. An
        # earlier 0.40 value was high enough to clip BOTH Red and Orange to
        # the identical floored value, erasing the Red>Orange signal entirely
        # — caught by test_wayanad_replay_red_exceeds_orange() in
        # demo_synthetic.py, which is exactly the kind of floor/signal
        # interaction this comment exists to flag for future zone edits.
        "ops_floor":   0.25,
        "reason":      "GSI Very High susceptibility; Wayanad Jul 2024 precedent (400+ deaths)",
    },
    {
        "name":        "Uttarakhand Char Dham corridor",
        "lat_center":  30.7,
        "lon_center":  79.1,
        "radius_deg":  1.0,
        # 0.26, not 0.38: the previous 0.38 floor collapsed No-warning,
        # Yellow, AND Orange (which computed to ~0.376 in this zone under
        # GSI High amplifier) to the same floored value. Verified: at 0.26,
        # quiet-day baseline (~0.247) is elevated to 0.26, while Yellow
        # (~0.311), Orange (~0.376), and Red (~0.463) remain fully
        # differentiated above the floor.
        # See test_chardham_floor_red_exceeds_orange() in demo_synthetic.py.
        "ops_floor":   0.26,
        "reason":      "Chorabari GLOF 2013; Tehri dam upstream; high pilgrim exposure",
    },
    {
        "name":        "Himachal Pradesh Chenab-Ravi headwaters",
        "lat_center":  32.5,
        "lon_center":  77.2,
        "radius_deg":  1.2,
        # 0.35 confirmed safe: in this zone (GSI Very High, moderate glacial
        # proximity ~0.50), computed OPS is approximately: No-warning=0.239,
        # Yellow=0.309, Orange=0.380, Red=0.473. Floor at 0.35 elevates
        # No-warning and Yellow (both below 0.35) while Orange (0.380) and
        # Red (0.473) still differentiate above it. Orange > floor by ~0.03
        # — narrow but preserved. If w7 weights are revised upward, re-check
        # this zone for the Wayanad interaction pattern.
        # See test_hp_chenab_floor_red_exceeds_orange() in demo_synthetic.py.
        "ops_floor":   0.35,
        "reason":      "Repeated HP cloudburst events 2022-2023; glaciated headwaters",
    },
]

def load_population_weight(pop_data_path: Optional[str] = None) -> np.ndarray:
    """
    Load population density weight per 0.25° cell over India.

    In production: load from India 2011 Census district-level population
    data, interpolated to the 0.25° grid and normalized to [0, 1].

    Alternative data source: GPW v4 (Gridded Population of the World)
    from SEDAC (NASA): https://sedac.ciesin.columbia.edu/data/set/gpw-v4-population-density-rev11
    Available at 0.25° resolution — download and regrid to ORBIT-MIND grid.

    In demo mode (no file path): uses a synthetic India population field
    that places high density over IGP (Indo-Gangetic Plain), coastal cities,
    and peninsular India. Close to correct for demonstrating the concept.

    IMPORTANT: The population weight is never zero — even a desert cell
    might have transit routes or water infrastructure. Minimum weight = 0.02.
    """
    if pop_data_path and Path(pop_data_path).exists():
        # Load real census/GPW data
        # Expect a .npy file of shape (N_LAT, N_LON) with values in [0, 1]
        arr = np.load(pop_data_path)
        if arr.shape != (N_LAT, N_LON):
            raise ValueError(
                f"Population array shape {arr.shape} != ({N_LAT}, {N_LON}). "
                f"Re-interpolate to ORBIT-MIND grid."
            )
        return arr

    print(
        "WARNING: Population weight file not found. Using synthetic India population.\n"
        "         Download GPW v4 0.25° from SEDAC before the finale.\n"
        "         Path expected: " + str(pop_data_path or "./data/pop_weight.npy")
    )
    return _synthetic_population_weight()


def _synthetic_population_weight() -> np.ndarray:
    """
    Approximate India population density field, normalized to [0, 1].
    Based on publicly known demographic distribution patterns.
    Not accurate at cell level — for demonstration only.
    """
    lon_grid, lat_grid = np.meshgrid(LONS, LATS)
    pop = np.zeros((N_LAT, N_LON))

    # Indo-Gangetic Plain (high density): lat 24-30, lon 72-88
    igp = np.exp(-((lat_grid - 27) ** 2) / 6 - ((lon_grid - 80) ** 2) / 30)
    pop += igp * 1.0

    # Mumbai metropolitan (approximate center: 19.1°N, 72.9°E)
    mumbai = np.exp(-((lat_grid - 19.1) ** 2 + (lon_grid - 72.9) ** 2) / 2)
    pop += mumbai * 0.9

    # Chennai (13.1°N, 80.3°E)
    chennai = np.exp(-((lat_grid - 13.1) ** 2 + (lon_grid - 80.3) ** 2) / 2)
    pop += chennai * 0.7

    # Kolkata (22.6°N, 88.4°E)
    kolkata = np.exp(-((lat_grid - 22.6) ** 2 + (lon_grid - 88.4) ** 2) / 2)
    pop += kolkata * 0.8

    # Bangalore (12.97°N, 77.59°E)
    blr = np.exp(-((lat_grid - 12.97) ** 2 + (lon_grid - 77.59) ** 2) / 2)
    pop += blr * 0.65

    # Himalayan foothills (lower density but not zero — disaster risk area)
    himalaya = np.exp(-((lat_grid - 30.5) ** 2) / 4) * 0.15
    pop += himalaya

    # Normalize to [0.02, 1.0] — minimum 2% weight everywhere
    pop = np.where(LAND_MASK, pop, 0.0)
    pmin, pmax = pop[LAND_MASK].min(), pop[LAND_MASK].max()
    if pmax > pmin:
        pop = 0.02 + 0.98 * (pop - pmin) / (pmax - pmin)
    pop = np.where(LAND_MASK, pop, 0.0)

    return pop


# ---------------------------------------------------------------------------
# OPS Calculator
# ---------------------------------------------------------------------------

class OPSCalculator:
    """
    Computes the Observation Priority Score for each grid cell.

    Parameters:
        w1: weight for ensemble spread (uncertainty signal)
        w2: weight for observation gap decay
        w3: weight for rate of change (urgency signal)
        w4: weight for population exposure (impact weight)
        gap_tau_hours: decay constant τ for observation gap term (default 24h)
        pop_data_path: path to population weight .npy file
        weights_path: path to JSON file with calibrated weights
    """

    DEFAULT_WEIGHTS = {
        # w1-w9 (ALL of them): REASONED DEFAULTS, NOT CALIBRATED against
        # real events. calibrate_weights() implements and tests the
        # leave-one-out procedure for w1-w6 (verified against synthetic
        # data — see demo_synthetic.py) but has not been run against the
        # real 12-event archive; see the module docstring above and
        # project_status.py for the current, verifiable calibration
        # status. These values are what OPSCalculator falls back to
        # whenever no calibrated_weights.json is found — see the
        # WARNING printed in __init__ below.
        #
        # Rescaling note: when w9=0.07 was added, w1-w8 were scaled by 0.93
        # so the nine weights still sum to 1.00. The relative ordering of
        # w1-w8 is unchanged — only their absolute magnitudes shifted slightly.
        "w1": 0.26,  # ensemble spread — primary forecast-uncertainty signal
        "w2": 0.14,  # observation gap (rapid-scan history)
        "w3": 0.09,  # rate of change
        "w4": 0.09,  # population exposure
        "w5": 0.17,  # IMD warning — NEEDS_CALIBRATION (observed-truth signal)
        "w6": 0.07,  # CWC river stage — NEEDS_CALIBRATION (river-adjacent cells)
        "w7": 0.05,  # glacial lake proximity — small; PRIORITY_ZONE floors carry
                     #   most of the GLOF-zone weight; this adds a continuous gradient
        "w8": 0.06,  # downstream infra risk — cells upstream of large dams score
                     #   higher regardless of current ensemble state
        "w9": 0.07,  # nowcast-ensemble disagreement (AI term, GraphCast vs NEPS-G)
                     #   PROVISIONAL — calibration deferred until GraphCast real-mode
                     #   inference is validated against held-out events. When
                     #   nowcast_uncertainty=None this term contributes zero.
    }
    # NOTE: weights sum to 1.00. If calibrate_weights() is run, it will
    # override all nine weights jointly. Do not adjust individual weights
    # without re-running calibration — the sum-to-1 constraint matters.

    def __init__(
        self,
        weights_path: Optional[str] = None,
        pop_data_path: Optional[str] = None,
        gap_tau_hours: float = 24.0,
    ):
        self.gap_tau_hours = gap_tau_hours
        self.pop_weight = load_population_weight(pop_data_path)

        if weights_path and Path(weights_path).exists():
            with open(weights_path) as f:
                loaded = json.load(f)
            self.weights = {k: float(v) for k, v in loaded.items()}
            print(f"Loaded calibrated weights from {weights_path}: {self.weights}")
        else:
            self.weights = self.DEFAULT_WEIGHTS.copy()
            print(
                f"WARNING: No calibrated weights file found at {weights_path}.\n"
                f"Using default weights: {self.weights}\n"
                f"Run calibrate_weights() pre-hackathon and save to 'calibrated_weights.json'."
            )

        self._validate_weights()

    def _validate_weights(self):
        """
        Validates and normalizes all nine weights.

        BUG FIX HISTORY: an earlier version only knew about w1-w6, silently
        ignoring w7/w8 so the true weight sum was ~1.11 while the method
        reported success. Then w7/w8 were added. Now w9 is added. The lesson:
        always list every key the OPS formula actually uses here, or the
        sum-to-1 constraint is quietly broken — a miscalibration, not a crash.

        Backward compatibility: legacy calibrated_weights.json files with
        fewer than nine keys are backfilled from DEFAULT_WEIGHTS and then
        renormalized jointly. Old 6-key or 8-key files load cleanly.
        """
        keys = ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9"]
        for k in keys:
            if k not in self.weights:
                self.weights[k] = self.DEFAULT_WEIGHTS[k]
                print(f"  NOTE: weight '{k}' missing from loaded weights — "
                      f"backfilled with default {self.DEFAULT_WEIGHTS[k]}. "
                      f"Re-run calibration to fit this jointly with the rest.")
            if self.weights[k] < 0:
                raise ValueError(
                    f"Weight '{k}' is negative ({self.weights[k]}). "
                    f"All weights must be >= 0."
                )

        total = sum(self.weights[k] for k in keys)
        if abs(total - 1.0) > 0.01:
            print(f"WARNING: Weights sum to {total:.3f}, not 1.0. "
                  f"Normalizing all nine jointly.")
            for k in keys:
                self.weights[k] /= total

    # ------------------------------------------------------------------
    # Term computation
    # ------------------------------------------------------------------

    def _term_spread(self, spread_map: np.ndarray) -> np.ndarray:
        """
        Normalize blended spread map to [0, 1].
        Input spread_map is in climatologically-normalized units (0–10+).
        Divide by 5.0 and clip: a 5× climatological spread gets score 1.0.
        
        Rationale: in NEPS-G + GEFS hindcast evaluation (Mamgain et al., 2024),
        extreme-event cells reached ~3–6× climatological spread during active
        monsoon events. A cap at 5.0 prevents extreme outliers from dominating.
        """
        return np.clip(spread_map / 5.0, 0.0, 1.0)

    def _term_gap(self, obs_gap_hours: np.ndarray) -> np.ndarray:
        """
        Exponential saturation function of observation gap:
            f(Δt) = 1 - exp(-Δt / τ)

        τ = gap_tau_hours (default 24h).
        At Δt = τ: f = 0.632
        At Δt = 3τ: f = 0.950
        At Δt = 7τ (168h cap): f ≈ 0.999

        Why exponential and not linear:
        - Cells with persistent cloud cover (e.g., monsoon cloud over NE India)
          will chronically have large gaps. Linear scaling would give them
          systematically high OPS regardless of atmospheric uncertainty.
        - Exponential saturation ensures that a 72-hour gap does not contribute
          3× more than a 24-hour gap — the marginal value of "one more missed
          observation" decreases as the gap grows.
        - For those chronically-cloudy cells, RISAT-1A (all-weather SAR) should
          be the sensor of choice; the tasking optimizer handles this separately.
        """
        return 1.0 - np.exp(-obs_gap_hours / self.gap_tau_hours)

    def _term_roc(self, roc_map: np.ndarray) -> np.ndarray:
        """
        Normalize rate of change to [0, 1].
        Input roc_map is in units of normalized spread per 6 hours.
        A change of 0.5 spread units per 6h (i.e., rapid intensification)
        gets score 1.0. Cap at 0.5.
        """
        return np.clip(roc_map / 0.5, 0.0, 1.0)

    def _term_pop(self) -> np.ndarray:
        """Population exposure weight — already in [0.02, 1.0] from load step."""
        return self.pop_weight

    def _term_imd(self, imd_map: Optional[np.ndarray]) -> np.ndarray:
        """
        IMD Heavy Rainfall Warning term (Improvement 2).
        Input is already a tier weight in {0.0, 0.3, 0.6, 1.0} from
        data_pipeline.imd_warning_weight_grid(). Clip defensively in case
        a future real-data path returns something outside that set.
        None -> zero contribution (backward-compatible 4-term behavior).
        """
        if imd_map is None:
            return np.zeros((N_LAT, N_LON))
        return np.clip(np.where(np.isnan(imd_map), 0, imd_map), 0.0, 1.0)

    def _term_cwc(self, cwc_map: Optional[np.ndarray]) -> np.ndarray:
        """
        CWC River Stage term (Improvement 3).
        Input is already a tier weight in {0.0, 0.3, 0.7, 1.0} from
        data_pipeline.cwc_risk_weight_grid(). None -> zero contribution.
        """
        if cwc_map is None:
            return np.zeros((N_LAT, N_LON))
        return np.clip(np.where(np.isnan(cwc_map), 0, cwc_map), 0.0, 1.0)

    def _term_glacial(self, glacial_map: Optional[np.ndarray]) -> np.ndarray:
        """
        Glacial lake proximity term (w7) — from friend's version.
        Input: (N_LAT, N_LON) proximity weight in [0,1] from
        data_pipeline.load_glacial_lake_layer().
        None -> zero contribution.
        """
        if glacial_map is None:
            return np.zeros((N_LAT, N_LON))
        return np.clip(np.where(np.isnan(glacial_map), 0, glacial_map), 0.0, 1.0)

    def _term_infra(self, infra_map: Optional[np.ndarray]) -> np.ndarray:
        """
        Downstream infrastructure risk term (w8) — from friend's version.
        Input: (N_LAT, N_LON) risk weight in [0,1] from
        data_pipeline.load_infrastructure_risk_layer().
        None -> zero contribution.
        """
        if infra_map is None:
            return np.zeros((N_LAT, N_LON))
        return np.clip(np.where(np.isnan(infra_map), 0, infra_map), 0.0, 1.0)

    def _term_nowcast(self, nowcast_uncertainty: Optional[np.ndarray]) -> np.ndarray:
        """
        Nowcast-ensemble disagreement term (w9) — AI component.

        Input: (N_LAT, N_LON) normalized uncertainty field [0, 1] produced by
        nowcast_model.PrecipNowcaster.forecast(). High values mean GraphCast
        and NEPS-G strongly disagree on 6h precipitation — the twin doesn't
        know what is about to happen, so observation priority is highest.

        None -> zero contribution (nowcast not yet wired, or demo mode without
        ensemble_mean_precip). The OPS formula still runs on w1-w8 only.

        CALIBRATION NOTE: w9=0.07 is provisional. It was set to match the
        scale of w7 (glacial proximity), which has a similar property:
        meaningful in specific high-risk cells, near-zero elsewhere. Validation
        requires demonstrating on held-out events that high disagreement cells
        preceded forecast busts — not yet done. Until that validation exists,
        w9 should be treated as directionally correct but not quantitatively
        trusted.
        """
        if nowcast_uncertainty is None:
            return np.zeros((N_LAT, N_LON), dtype=np.float32)
        # Input is already normalized to [0,1] by nowcast_model.py — no
        # additional scaling needed. NaN over ocean → treat as zero.
        return np.clip(
            np.where(np.isnan(nowcast_uncertainty), 0.0, nowcast_uncertainty),
            0.0, 1.0,
        ).astype(np.float32)

    # ------------------------------------------------------------------
    # Priority Zone Floors (from friend's version — Item 7)
    # ------------------------------------------------------------------

    @staticmethod
    def apply_priority_floors(
        ops: np.ndarray,
        zones: Optional[list] = None,
    ) -> np.ndarray:
        """
        Apply a minimum OPS floor for named high-risk zones.
        Called AFTER the weighted sum and amplifiers, BEFORE final land-mask.

        WHY FLOORS MATTER:
        Without a floor, the Teesta-Lhonak corridor might get OPS=0.15 during
        a clear-sky period with low ensemble spread. The floor ensures critical
        zones are never starved of satellite coverage, encoding human expert
        knowledge that some areas require permanent elevated monitoring
        regardless of the model state.

        WHY BEFORE NORMALIZATION:
        Floors are set in absolute OPS units [0,1]. Applying them before the
        final np.clip preserves their intended meaning. Applying after would
        require knowing the post-normalization scale, which varies per run.

        Args:
            ops:   (N_LAT, N_LON) OPS array, before final land-mask application.
            zones: list of zone dicts. Defaults to PRIORITY_ZONES if None.

        Returns:
            ops with floors applied (modified in-place copy).
        """
        from data_pipeline import LATS, LONS, N_LAT, N_LON

        if zones is None:
            zones = PRIORITY_ZONES

        ops = ops.copy()
        for zone in zones:
            lat_c = zone["lat_center"]
            lon_c = zone["lon_center"]
            r = zone["radius_deg"]
            floor_val = zone["ops_floor"]

            li_min = max(0, int((lat_c - r - LATS[0]) / 0.25))
            li_max = min(N_LAT, int((lat_c + r - LATS[0]) / 0.25) + 1)
            lj_min = max(0, int((lon_c - r - LONS[0]) / 0.25))
            lj_max = min(N_LON, int((lon_c + r - LONS[0]) / 0.25) + 1)

            region = ops[li_min:li_max, lj_min:lj_max]
            ops[li_min:li_max, lj_min:lj_max] = np.maximum(region, floor_val)

        return ops

    # ------------------------------------------------------------------
    # Main OPS computation
    # ------------------------------------------------------------------

    def compute(
        self,
        spread_map: np.ndarray,
        obs_gap_hours: np.ndarray,
        roc_map: np.ndarray,
        imd_map: Optional[np.ndarray] = None,
        cwc_map: Optional[np.ndarray] = None,
        gsi_amplifier: Optional[np.ndarray] = None,
        deformation_flag: Optional[np.ndarray] = None,
        glacial_map: Optional[np.ndarray] = None,
        infra_map: Optional[np.ndarray] = None,
        nowcast_uncertainty: Optional[np.ndarray] = None,
        priority_zones: Optional[list] = None,
        return_attribution: bool = False,
        strict: bool = False,
    ):
        """
        Compute OPS for every grid cell using the nine-term formula plus
        the two multiplicative amplifiers (see module docstring).

        Args:
            spread_map:          (N_LAT, N_LON), blended normalized ensemble spread.
            obs_gap_hours:       (N_LAT, N_LON), hours since last observation.
            roc_map:             (N_LAT, N_LON), max rate of spread change.
            imd_map:             (N_LAT, N_LON) or None. IMD tier weight grid.
            cwc_map:             (N_LAT, N_LON) or None. CWC tier weight grid.
            gsi_amplifier:       (N_LAT, N_LON) or None. GSI susceptibility weight.
            deformation_flag:    (N_LAT, N_LON) binary {0,1} or None. InSAR flag.
            glacial_map:         (N_LAT, N_LON) or None. Glacial lake proximity.
            infra_map:           (N_LAT, N_LON) or None. Infrastructure risk weight.
            nowcast_uncertainty: (N_LAT, N_LON) or None. Normalized [0,1] uncertainty
                                 from nowcast_model.PrecipNowcaster.forecast().
                                 Where GraphCast and NEPS-G strongly disagree,
                                 this term is high → higher OPS → observation priority.
                                 None → w9 contributes 0 (safe backward compat).
            priority_zones:      list of zone dicts for apply_priority_floors().
                                 None uses the module-level PRIORITY_ZONES defaults.
            return_attribution:  if True, also return a dict of the nine weighted
                                 base-term contributions and two amplifier factors
                                 per cell (used by anticipatory_action.py).
            strict:              [ADDED] if True, raise ValueError immediately if
                                 any field named in OPS_PRODUCTION_FIELDS is None,
                                 instead of silently letting that term contribute 0.
                                 Every production call site (run_pipeline.py,
                                 visualize.py, validate.py, what_if_simulator.py)
                                 should pass strict=True. Test call sites that
                                 intentionally probe partial-input behavior should
                                 leave this False. See OPS_PRODUCTION_FIELDS above
                                 for why this exists — it's not defensive
                                 boilerplate, it caught three real bugs on
                                 first use.

        Returns:
            ops: (N_LAT, N_LON), values in [0, 1], NaN over ocean.
            attribution (only if return_attribution=True): dict of
                {"w1_spread":..., ..., "w8_infra":..., "w9_nowcast":...,
                 "gsi_amp_factor":..., "deform_amp_factor":...} each (N_LAT, N_LON).

        Backward compatibility: calling with only the first three positional
        args reproduces the 1.0 four-term behavior (all new terms → 0,
        both amplifier factors → 1.0). nowcast_uncertainty=None is the safe
        default when GraphCast is not yet wired. strict=False (default)
        preserves this exact behavior — nothing about existing call sites
        changes unless they opt into strict=True.
        """
        if strict:
            _local = locals()
            missing = [f for f in OPS_PRODUCTION_FIELDS if _local.get(f) is None]
            if missing:
                raise ValueError(
                    f"OPSCalculator.compute(strict=True) called with missing field(s): "
                    f"{missing}. A production call site must supply every field in "
                    f"OPS_PRODUCTION_FIELDS or explicitly pass a documented zero/neutral "
                    f"array with a comment explaining why (see validate.py's Wayanad "
                    f"backtest for the correct pattern: cwc_map=np.zeros(...) with a "
                    f"'correctly inapplicable — not a flood' comment, not a bare omission)."
                )


        t1 = self._term_spread(np.where(np.isnan(spread_map), 0, spread_map))
        t2 = self._term_gap(obs_gap_hours)
        t3 = self._term_roc(np.where(np.isnan(roc_map), 0, roc_map))
        t4 = self._term_pop()
        t5 = self._term_imd(imd_map)
        t6 = self._term_cwc(cwc_map)
        t7 = self._term_glacial(glacial_map)
        t8 = self._term_infra(infra_map)
        t9 = self._term_nowcast(nowcast_uncertainty)   # AI term — zero when None

        w5_term = self.weights["w5"] * t5
        w6_term = self.weights["w6"] * t6
        w7_term = self.weights.get("w7", 0.05) * t7
        w8_term = self.weights.get("w8", 0.06) * t8
        w9_term = self.weights.get("w9", 0.07) * t9   # provisional; see _term_nowcast

        base = (
            self.weights["w1"] * t1
            + self.weights["w2"] * t2
            + self.weights["w3"] * t3
            + self.weights["w4"] * t4
            + w5_term
            + w6_term
            + w7_term
            + w8_term
            + w9_term
        )

        if gsi_amplifier is None:
            gsi_factor = np.ones((N_LAT, N_LON))
        else:
            gsi_factor = 1.0 + np.where(np.isnan(gsi_amplifier), 0, gsi_amplifier)

        if deformation_flag is None:
            deform_factor = np.ones((N_LAT, N_LON))
        else:
            deform_factor = 1.0 + 0.4 * np.where(
                np.isnan(deformation_flag), 0, deformation_flag
            )

        ops = base * gsi_factor * deform_factor

        # Apply priority zone floors BEFORE clipping and land mask.
        ops = self.apply_priority_floors(ops, zones=priority_zones)

        # Clip after amplification and floors.
        ops = np.clip(ops, 0.0, 1.0)

        # Apply land mask.
        ops = np.where(LAND_MASK, ops, np.nan)

        if not return_attribution:
            return ops

        attribution = {
            "w1_spread":         np.where(LAND_MASK, self.weights["w1"] * t1, np.nan),
            "w2_gap":            np.where(LAND_MASK, self.weights["w2"] * t2, np.nan),
            "w3_roc":            np.where(LAND_MASK, self.weights["w3"] * t3, np.nan),
            "w4_pop":            np.where(LAND_MASK, self.weights["w4"] * t4, np.nan),
            "w5_imd":            np.where(LAND_MASK, w5_term, np.nan),
            "w6_cwc":            np.where(LAND_MASK, w6_term, np.nan),
            "w7_glacial":        np.where(LAND_MASK, w7_term, np.nan),
            "w8_infra":          np.where(LAND_MASK, w8_term, np.nan),
            "w9_nowcast":        np.where(LAND_MASK, w9_term, np.nan),
            "gsi_amp_factor":    np.where(LAND_MASK, gsi_factor, np.nan),
            "deform_amp_factor": np.where(LAND_MASK, deform_factor, np.nan),
        }
        return ops, attribution

    def top_cells(self, ops: np.ndarray, n: int = 50) -> list:
        """
        Return the top-N OPS cells as a list of dicts, sorted descending.
        Used by coverage_optimizer and the dashboard.
        """
        flat = ops.ravel()
        valid_idx = np.where(~np.isnan(flat))[0]
        sorted_idx = valid_idx[np.argsort(-flat[valid_idx])][:n]

        results = []
        for idx in sorted_idx:
            li, lj = np.unravel_index(idx, (N_LAT, N_LON))
            results.append({
                "lat": float(LATS[li]),
                "lon": float(LONS[lj]),
                "ops": float(flat[idx]),
                "li": int(li),
                "lj": int(lj),
            })
        return results


# ---------------------------------------------------------------------------
# Weight calibration
# ---------------------------------------------------------------------------

_VALID_PROVENANCE = {
    # No claim made. This is the safe default — anything reading this
    # value back must treat "unspecified" the same as "not validated
    # against real history," never as an affirmative claim either way.
    "unspecified",
    # Caller acknowledges the input arrays are synthetic/smoke-test data
    # (e.g. demo_synthetic.py's own regression tests). Proves the grid
    # search runs and the output schema is correct. Proves nothing about
    # real-world recall.
    "synthetic_smoke_test",
    # Caller asserts the input arrays came from real NEPS-G/GEFS spread
    # and real NDMA/IMD-documented affected cells, but for fewer than
    # all 12 events listed in this function's docstring (e.g. calibration
    # set only, holdout withheld, or partial archive collected so far).
    "real_partial_archive",
    # Caller asserts the input arrays came from the real, fully-collected
    # 12-event 2018-2023 archive described in this function's docstring.
    # This is the ONLY value that justifies an unhedged "calibrated
    # against documented events" claim in README/JUDGE_QA.md.
    "real_full_2018_2023_archive",
}


def calibrate_weights(
    historical_spread_maps: list,
    historical_gap_maps: list,
    historical_roc_maps: list,
    event_cells: list,
    historical_imd_maps: Optional[list] = None,
    historical_cwc_maps: Optional[list] = None,
    output_path: str = "calibrated_weights.json",
    recall_threshold_pct: float = 20.0,
    gap_tau_hours: float = 24.0,
    data_provenance: str = "unspecified",
) -> dict:
    """
    Calibrate OPS weights empirically against documented Indian extreme events.

    For each historical event, the "correct answer" is: the affected grid
    cells should appear in the top-(recall_threshold_pct)% OPS cells in the
    24-hour window before event onset.

    Solves via grid search on the weight simplex (wi >= 0.05, sum to 1).
    The objective (recall) is a step function and not differentiable, so LP
    cannot be applied directly to the raw recall objective. The docstring
    previously claimed LP — that was incorrect; this is a grid search.

    ORBIT-MIND 2.0: if historical_imd_maps and historical_cwc_maps are both
    provided (one (N_LAT,N_LON) array per event, IMD/CWC tier-weight grids
    at T-24h), this runs a 6D grid search over w1..w6. If either is omitted,
    this runs the ORIGINAL 4D search exactly as before (w5=w6=0, identical
    numerics to the 1.0 calibration) — fully backward compatible.

    THE 6D PATH IS NOT YET RUNNABLE WITH REAL DATA: it requires archived
    IMD warning tiers and CWC gauge levels at T-24h for the same 12 events
    listed below, which have not been collected (this is a real,
    non-trivial research task — pulling old IMD bulletin PDFs and CWC
    level records from 2018-2023 is mostly manual). The 6D grid-search
    CODE is correct and tested (see demo_synthetic.py) against synthetic
    historical_imd_maps/historical_cwc_maps. Treat "the calibration
    machinery is ready" and "the calibration has been run on real history"
    as two separate claims — only the first is currently true.

    BUG FIX (carried over from 1.0): gap_tau_hours was hardcoded to 24.0
    inside compute_recall, ignoring any OPSCalculator initialized with a
    custom tau. Now passed as a parameter so calibration is consistent
    with the deployed calculator.

    Args:
        historical_spread_maps: list of (N_LAT, N_LON) spread arrays,
                                 one per event at T-24h.
        historical_gap_maps:    list of (N_LAT, N_LON) gap arrays.
        historical_roc_maps:    list of (N_LAT, N_LON) roc arrays.
        event_cells:            list of lists of (li, lj) tuples — which
                                 cells were affected in each event.
        historical_imd_maps:    optional list of (N_LAT, N_LON) IMD tier-weight
                                 arrays at T-24h. Triggers the 6D search.
        historical_cwc_maps:    optional list of (N_LAT, N_LON) CWC tier-weight
                                 arrays at T-24h. Triggers the 6D search.
        output_path:            where to save calibrated weights JSON.
        recall_threshold_pct:   cells must appear in top-X% to count as recalled.
        gap_tau_hours:          decay constant for gap term; must match deployed
                                 OPSCalculator.gap_tau_hours.
        data_provenance:        one of _VALID_PROVENANCE (see that set's inline
                                 comments for exact meaning of each value).
                                 REQUIRED to be set honestly by the caller —
                                 this function cannot verify on its own whether
                                 the arrays it was handed are real historical
                                 data or synthetic test fixtures; that fact
                                 only the caller knows. Defaults to
                                 "unspecified" precisely so that forgetting to
                                 set it can never be silently upgraded into a
                                 real-calibration claim downstream. Written
                                 into a sidecar file (see below) so that
                                 project_status.py — and, through it, any
                                 documentation the team writes for judges —
                                 can check the true provenance instead of
                                 trusting a hand-written claim to stay in
                                 sync with what was actually run.

    Side effect:
        Writes a sidecar file `<output_path stem>.provenance.json` alongside
        the weights file, e.g. `calibrated_weights.json` ->
        `calibrated_weights.provenance.json`. This is a SEPARATE file, not a
        new key inside the weights JSON — OPSCalculator._validate_weights()
        does `float(v)` over every top-level key in the weights file, and
        demo_synthetic.py::test_calibrate_weights_writes_complete_eight_key_file
        asserts the weights file's key set is EXACTLY {w1..w9}. Putting
        provenance metadata inside that file would break both. The sidecar
        records: data_provenance, n_events, used_6d, recall_achieved,
        generated_at_utc.

    Returns:
        dict: {'w1': float, ..., 'w4': float} (4D path), or
              {'w1': float, ..., 'w6': float} (6D path).

    Pre-computation required:
        Pull the following 12 events from NDMA Annual Reports and IMDAA:
        1.  Cyclone Amphan, May 2020 (West Bengal coast)
        2.  Cyclone Fani, April 2019 (Odisha coast)
        3.  Uttarakhand flash floods, October 2021
        4.  Chennai floods, November 2021
        5.  Kerala floods, August 2018
        6.  Kerala floods, October 2021
        7.  Maharashtra floods, July 2021
        8.  Himachal Pradesh floods, August 2023
        9.  Uttarakhand floods, August 2022
        10. Assam floods, June 2022
        11. Rajasthan cloudbursts, August 2021
        12. Odisha cyclone Yaas, May 2021

        For each event: extract NEPS-G + GEFS spread at T-24h from TIGGE.
        Extract IMD affected district coordinates from NDMA situation reports.
        For the 6D path: also pull the IMD bulletin tier and nearest CWC
        gauge level(s) in force at T-24h for each event from IMD's archived
        PDF bulletins and CWC's historical level records — no API for this,
        it's manual archival research. Save as .npy arrays matching the
        ORBIT-MIND 0.25° grid.

    VALIDATION NOTE: For honest out-of-sample performance, split events into
    calibration (events 1-8) and holdout (events 9-12). Run calibrate_weights()
    on the calibration set only, then evaluate recall on the holdout set separately.
    The recall you report to judges should be the HOLDOUT recall, not the
    calibration recall — the latter is always optimistically biased.
    """
    if not historical_spread_maps:
        raise ValueError("No historical data provided. Cannot calibrate weights.")

    if data_provenance not in _VALID_PROVENANCE:
        raise ValueError(
            f"data_provenance={data_provenance!r} is not a recognized value. "
            f"Must be one of {sorted(_VALID_PROVENANCE)}. This is deliberately "
            f"strict: a typo here (e.g. 'real_full_2018-2023_archive' with a "
            f"hyphen) would otherwise silently fall through to a value nothing "
            f"downstream checks for, and project_status.py would then report "
            f"this calibration as if it never declared its provenance at all."
        )

    n_events = len(historical_spread_maps)
    if n_events < 6:
        warnings.warn(
            f"Only {n_events} events provided for calibration. "
            f"Minimum recommended is 6. Weights may be overfit."
        )

    use_6d = historical_imd_maps is not None and historical_cwc_maps is not None
    if use_6d:
        if len(historical_imd_maps) != n_events or len(historical_cwc_maps) != n_events:
            raise ValueError(
                f"historical_imd_maps ({len(historical_imd_maps)}) and "
                f"historical_cwc_maps ({len(historical_cwc_maps)}) must each "
                f"have {n_events} entries, one per event."
            )

    pop_weight = load_population_weight()
    n_land = int(LAND_MASK.sum())
    threshold_k = max(1, int(n_land * recall_threshold_pct / 100))

    print(f"Calibrating on {n_events} events ({'6D: w1-w6' if use_6d else '4D: w1-w4'}). "
          f"Top-{recall_threshold_pct}% = {threshold_k} cells.")

    def compute_recall(weights_tuple, normalize=True):
        """Compute mean recall across all events for given weights.
        weights_tuple is (w1,w2,w3,w4) or (w1,w2,w3,w4,w5,w6)."""
        ws = list(weights_tuple)
        if normalize:
            total = sum(ws)
            if total < 1e-8:
                return 0.0
            ws = [w / total for w in ws]

        recalls = []
        for i in range(n_events):
            s_map = historical_spread_maps[i]
            g_map = historical_gap_maps[i]
            r_map = historical_roc_maps[i]
            affected = event_cells[i]

            t1 = np.clip(np.where(np.isnan(s_map), 0, s_map) / 5.0, 0, 1)
            # BUG FIX: was hardcoded tau=24.0; now uses gap_tau_hours parameter
            t2 = 1.0 - np.exp(-g_map / gap_tau_hours)
            t3 = np.clip(np.where(np.isnan(r_map), 0, r_map) / 0.5, 0, 1)
            t4 = pop_weight

            ops = ws[0] * t1 + ws[1] * t2 + ws[2] * t3 + ws[3] * t4

            if use_6d:
                t5 = np.clip(np.where(np.isnan(historical_imd_maps[i]), 0, historical_imd_maps[i]), 0, 1)
                t6 = np.clip(np.where(np.isnan(historical_cwc_maps[i]), 0, historical_cwc_maps[i]), 0, 1)
                ops = ops + ws[4] * t5 + ws[5] * t6

            ops = np.where(LAND_MASK, ops, -1)

            flat_ops = ops.ravel()
            top_k_idx = set(np.argsort(-flat_ops)[:threshold_k])

            n_affected = len(affected)
            if n_affected == 0:
                continue
            n_recalled = sum(
                1 for (li, lj) in affected
                if np.ravel_multi_index((li, lj), (N_LAT, N_LON)) in top_k_idx
            )
            recalls.append(n_recalled / n_affected)

        return float(np.mean(recalls)) if recalls else 0.0

    best_recall = 0.0
    best_weights = OPSCalculator.DEFAULT_WEIGHTS.copy()

    if not use_6d:
        # Original 4D grid search (w5=w6=0), numerically identical to 1.0.
        print("Running 4D grid search for weight calibration (~5-10 minutes)...")
        grid_pts = np.linspace(0.05, 0.85, 12)

        for w1 in grid_pts:
            for w2 in grid_pts:
                if w1 + w2 > 0.92:
                    continue
                for w3 in grid_pts:
                    if w1 + w2 + w3 > 0.97:
                        continue
                    w4 = 1.0 - w1 - w2 - w3
                    if w4 < 0.05:
                        continue

                    recall = compute_recall((w1, w2, w3, w4), normalize=False)
                    if recall > best_recall:
                        best_recall = recall
                        best_weights = {
                            "w1": round(w1, 3), "w2": round(w2, 3),
                            "w3": round(w3, 3), "w4": round(w4, 3),
                            "w5": 0.0, "w6": 0.0,
                        }
    else:
        # 6D grid search. Coarser per-dimension resolution than the 4D
        # search (6 pts/dim vs 12) to keep runtime tractable: 6^5 = 7,776
        # combinations (w6 determined by the simplex constraint) x n_events,
        # vs. the 4D search's 12^3 = 1,728. Both are seconds-to-low-minutes
        # for this grid size (4,060 land cells) — re-tune grid_pts if this
        # is ever run on a much larger grid.
        print("Running 6D grid search for weight calibration (coarser grid, ~similar runtime)...")
        grid_pts = np.linspace(0.05, 0.75, 6)

        for w1 in grid_pts:
            for w2 in grid_pts:
                if w1 + w2 > 0.90:
                    continue
                for w3 in grid_pts:
                    if w1 + w2 + w3 > 0.93:
                        continue
                    for w4 in grid_pts:
                        if w1 + w2 + w3 + w4 > 0.95:
                            continue
                        for w5 in grid_pts:
                            running = w1 + w2 + w3 + w4 + w5
                            if running > 0.97:
                                continue
                            w6 = 1.0 - running
                            if w6 < 0.05:
                                continue

                            recall = compute_recall((w1, w2, w3, w4, w5, w6), normalize=False)
                            if recall > best_recall:
                                best_recall = recall
                                best_weights = {
                                    "w1": round(w1, 3), "w2": round(w2, 3),
                                    "w3": round(w3, 3), "w4": round(w4, 3),
                                    "w5": round(w5, 3), "w6": round(w6, 3),
                                }

    print(f"Calibration complete.")
    print(f"  Best recall: {best_recall:.3f} ({best_recall*100:.1f}% of affected cells in top-{recall_threshold_pct}%)")
    print(f"  Fit weights (w1–w6, grid-searched): {best_weights}")
    print(f"  w7 and w8 will be appended as literature defaults and the full")
    print(f"  eight-key set renormalized to sum to 1.0 — see below.")
    print(f"  w9 (nowcast-ensemble disagreement) set to provisional default "
          f"{OPSCalculator.DEFAULT_WEIGHTS['w9']}; calibration deferred to "
          f"real GraphCast inference.")

    if best_recall < 0.4:
        warnings.warn(
            f"Calibration recall is low ({best_recall:.2f}). "
            f"Possible causes:\n"
            f"  (1) Historical event data is misaligned (check IMDAA coordinate ordering).\n"
            f"  (2) Ensemble spread at T-24h is genuinely uninformative for these events.\n"
            f"  (3) Affected cells are in high-OPS zones regardless of weights (collinear problem).\n"
            f"Check individual event recalls to diagnose."
        )

    # w7 (glacial lake) and w8 (infra risk) are NOT searched by this grid
    # search — there is no historical archive yet matching ICIMOD/NDMA dam
    # ground truth to the 12 calibration events at T-24h (see module
    # docstring and README Known Weaknesses). Rather than writing a
    # partial 6-key file and relying on OPSCalculator._validate_weights()
    # to silently backfill+renormalize on next load (which works, but
    # hides the fact that w7/w8 were never actually calibrated), we
    # backfill them here explicitly and rescale the FULL eight-key set
    # to sum to 1.0, so the saved file is honest about what every number
    # in it means: w1-w6 are fit; w7-w8 are literature defaults along
    # for the ride at a fixed ratio to each other.
    w1_w6_sum = sum(best_weights.values())
    best_weights["w7"] = OPSCalculator.DEFAULT_WEIGHTS["w7"]
    best_weights["w8"] = OPSCalculator.DEFAULT_WEIGHTS["w8"]
    best_weights["w9"] = OPSCalculator.DEFAULT_WEIGHTS["w9"]   # provisional; uncalibrated
    full_sum = w1_w6_sum + best_weights["w7"] + best_weights["w8"] + best_weights["w9"]
    for k in best_weights:
        best_weights[k] = round(best_weights[k] / full_sum, 4)
    print(f"  w7 (glacial), w8 (infra), w9 (nowcast): NOT calibrated — "
          f"literature/provisional defaults, rescaled into the full sum-to-1 set: "
          f"w7={best_weights['w7']}, w8={best_weights['w8']}, w9={best_weights['w9']}")

    # Save
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(best_weights, f, indent=2)
    print(f"  Saved calibrated weights (9 keys, w7/w8/w9 uncalibrated) to {output_path}")

    # Provenance sidecar — see docstring "Side effect" note for why this is
    # a separate file rather than a key inside best_weights/output_path.
    # This is the artifact project_status.py reads to answer "was this
    # actually calibrated against real events, or just exercised on test
    # data?" without trusting a hand-maintained claim in README/JUDGE_QA.md
    # to have stayed in sync with what was actually run.
    import datetime as _dt
    provenance_path = str(Path(output_path).with_suffix("")) + ".provenance.json"
    provenance = {
        "data_provenance": data_provenance,
        "n_events": n_events,
        "used_6d": use_6d,
        "recall_achieved": round(best_recall, 4),
        "recall_threshold_pct": recall_threshold_pct,
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    with open(provenance_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    if data_provenance == "unspecified":
        warnings.warn(
            "calibrate_weights() was called with data_provenance='unspecified' "
            "(the default). The saved weights file exists now, but nothing "
            "confirms whether it came from real historical events or test "
            "fixtures. project_status.py will report this calibration as "
            "NOT verified-real until a call site explicitly passes "
            "data_provenance='real_partial_archive' or "
            "'real_full_2018_2023_archive'. If this run used real data, "
            "re-run with that argument set — don't just edit the sidecar "
            "file by hand."
        )
    print(f"  Saved provenance record to {provenance_path}: {provenance}")

    return best_weights


def load_or_default_weights(weights_path: str = "calibrated_weights.json") -> dict:
    """
    Load calibrated weights if available, else return defaults with a warning.
    Use this in the dashboard for fallback-safe loading.
    """
    if Path(weights_path).exists():
        with open(weights_path) as f:
            return json.load(f)
    else:
        print(
            f"WARNING: calibrated_weights.json not found. Using defaults.\n"
            f"Run calibrate_weights() before the finale."
        )
        return OPSCalculator.DEFAULT_WEIGHTS.copy()
