"""
data_assimilation.py — first-pass sequential state blending for TwinState.

WHY THIS FILE EXISTS
---------------------
PS05's own text names "Data Assimilation" explicitly: "Leveraging advances
in Artificial Intelligence, Machine Learning, and Data Assimilation, the
system fuses heterogeneous datasets to generate near-real-time climate
states." Through ORBIT-MIND 2.1, this codebase had none. `TwinState.load()`
reads the previous run's persisted state into memory, and `TwinState.update()`
immediately overwrites every field with the new run's freshly computed
values via a plain `setattr` — the loaded prior state is read and then never
looked at again. `run_pipeline.py` had (and, until this file, still has as a
now-corrected comment) a comment claiming "the twin accumulates knowledge
across runs" directly above that overwrite call. It didn't. This was found
during independent review, not asserted from the start — see the comment
this replaces in run_pipeline.py for the exact wording that was wrong.

WHAT THIS IS, STATED PRECISELY SO IT ISN'T OVERCLAIMED
---------------------------------------------------------
A simple sequential blending scheme:

    analysis = (1 - K) * background + K * observation

...where `background` is the field's value from the twin's PREVIOUS
persisted state (loaded from disk) and `observation` is this run's freshly
computed value, blended with a single FIXED scalar gain K per field — no
spatial error covariance modeling, no adjoint, no ensemble of perturbed
states. This is a first-pass, DA-*inspired* update. It is explicitly NOT:
  - Optimal Interpolation (which would model background/observation error
    covariance spatially, not with one constant per field),
  - 4D-Var (which would minimize a cost function over a time window using
    an adjoint model),
  - an Ensemble Kalman Filter (which would derive the gain FROM an
    ensemble's actual spread, not from a hand-picked constant).
Say this plainly if asked. The gap between this and a real operational DA
system is large and is not being papered over — see each gain constant's
provenance comment below for exactly how little is being claimed about it.

WHERE THIS IS APPLIED, AND WHERE IT DELIBERATELY IS NOT
----------------------------------------------------------
Only `drought_index` and `sst_anomaly` — the two sector-track fields where
temporal persistence is the physically correct behavior (drought evolves
over weeks; SST anomalies have real week-scale autocorrelation from ocean
mixed-layer heat capacity, a citable physical fact independent of this
module's guessed gain magnitude). Deliberately NOT applied to `ops_map`,
`nowcast_precip`, `ensemble_spread`, or any other fast, event-driven field
— blending in a stale prior there would make the twin's most safety-relevant
numbers (tasking-driving OPS) laggy and WRONG, not more sophisticated. This
boundary is a design decision, not an oversight; see blend_twin_fields()'s
BLENDED_FIELDS constant for the enforced allowlist.

`reservoir_margin` is also deliberately excluded: a fresh reservoir-storage
reading from a bulletin IS the current ground truth, not a noisy
observation of some underlying persistent state that benefits from being
smoothed against a stale prior.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class _Gain:
    """Same provenance-disclosure pattern as what_if_simulator.py's
    _Coefficient — a fixed scalar blend weight, honestly labeled with how
    much is actually known about its magnitude."""
    value: float
    provenance: str
    note: str


# K=0 means "ignore the new observation entirely, keep the old background
# forever" (wrong — the twin would never update). K=1 means "ignore the
# background entirely" (the pre-2.2 behavior, pure overwrite, no memory).
# Both gains below sit well inside (0, 1): weighted toward the background,
# because both target fields evolve slowly and a single pipeline run's
# fresh observation is not more trustworthy than several runs of accumulated
# persistence — but not so far toward the background that the twin stops
# responding to real change.
DROUGHT_GAIN = _Gain(
    value=0.3,
    provenance="MECHANISM_ONLY_NOT_CITED_UNCALIBRATED",
    note="Drought evolves over weeks; weighting 70% toward the persisted "
         "background is a reasonable engineering default for a slow-moving "
         "field, not a fitted or cited smoothing constant. If real "
         "multi-week rainfall-deficit autocorrelation data is ever "
         "available, THAT should set this number, not this comment.",
)
SST_GAIN = _Gain(
    value=0.4,
    provenance="MECHANISM_CITED_PERSISTENCE_UNCALIBRATED",
    note="Ocean mixed-layer heat capacity giving SST real week-scale "
         "autocorrelation is a citable physical fact (unlike the "
         "monsoon-teleconnection DIRECTION claim in "
         "sector_data_pipeline.py's ocean_sst_drought_modifier(), which is "
         "explicitly NOT cited because it's actively debated) — but the "
         "specific 0.4 gain value is still a guessed magnitude, not fitted "
         "against real SST persistence statistics.",
)


def sequential_blend(
    background: Optional[np.ndarray],
    observation: np.ndarray,
    gain: float,
) -> np.ndarray:
    """
    Core primitive: analysis = (1-gain)*background + gain*observation,
    cell-by-cell, with NaN handled explicitly rather than left to numpy's
    default NaN-poisons-everything arithmetic:
      - background is None (no prior state — first run ever, or the prior
        state predates this field existing): return observation unchanged.
        There is nothing to blend against.
      - a cell is NaN in background but not observation (e.g. sst_anomaly's
        land/ocean mask, or a field that didn't exist in an older prior
        state): use observation at that cell — a background that doesn't
        exist can't be blended into anything.
      - a cell is NaN in observation but not background: use background —
        this run genuinely has no fresh reading there.
      - both NaN: stay NaN.
      - shape mismatch between background and observation (e.g. the grid
        resolution changed between runs): treated the same as
        background=None, since the two arrays don't describe the same
        cells and blending them would silently corrupt data rather than
        raise — this is deliberately conservative, not silently lossy.

    gain must be in [0, 1] — enforced, not just documented, because a
    gain outside that range would mean the analysis could end up outside
    the range spanned by background and observation, which defeats the
    entire point of calling this a blend.
    """
    if not (0.0 <= gain <= 1.0):
        raise ValueError(f"gain must be in [0, 1], got {gain}")

    if background is None:
        return observation.copy()
    if background.shape != observation.shape:
        return observation.copy()

    bg_nan = np.isnan(background)
    obs_nan = np.isnan(observation)

    analysis = (1.0 - gain) * np.where(bg_nan, 0.0, background) + \
               gain * np.where(obs_nan, 0.0, observation)

    # Overwrite the cells where the plain weighted-sum-with-zero-fill
    # above would be wrong: use observation where only background is NaN,
    # background where only observation is NaN, NaN where both are.
    analysis = np.where(bg_nan & ~obs_nan, observation, analysis)
    analysis = np.where(obs_nan & ~bg_nan, background, analysis)
    analysis = np.where(bg_nan & obs_nan, np.nan, analysis)

    return analysis.astype(observation.dtype)


# The enforced allowlist of fields this module will blend — see module
# docstring's "WHERE THIS IS APPLIED, AND WHERE IT DELIBERATELY IS NOT"
# section for the reasoning behind each inclusion/exclusion. Kept as an
# explicit dict (field_name -> _Gain) rather than blending "whatever keys
# happen to be passed in" so that adding a new fast-moving field to
# TwinState later can't silently start getting blended just because it
# shares a dict with drought_index — a maintainer has to deliberately add
# it here.
BLENDED_FIELDS = {
    "drought_index": DROUGHT_GAIN,
    "sst_anomaly": SST_GAIN,
}


def blend_twin_fields(prior_twin, new_fields: dict) -> dict:
    """
    Takes the TwinState loaded from the PREVIOUS run (prior_twin, from
    TwinState.load()) and a dict of this run's freshly computed field
    values (new_fields — the same kind of dict that gets passed into
    twin.update(**new_fields) in run_pipeline.py). Returns a new dict
    with BLENDED_FIELDS's entries replaced by their sequentially-blended
    analysis, and every other key passed through completely unchanged.

    This function does not mutate prior_twin or new_fields.
    """
    result = dict(new_fields)
    for field_name, gain_spec in BLENDED_FIELDS.items():
        if field_name not in new_fields:
            continue
        background = getattr(prior_twin, field_name, None)
        observation = new_fields[field_name]
        result[field_name] = sequential_blend(background, observation, gain_spec.value)
    return result
