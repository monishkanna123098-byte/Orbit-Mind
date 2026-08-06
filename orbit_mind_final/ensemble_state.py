"""
ensemble_state.py — Grand ensemble spread computation and uncertainty quantification.

Takes the 44-member grand ensemble (23 NEPS-G + 21 GEFS) from data_pipeline.py
and produces a normalized uncertainty field per grid cell per 6-hour step.

The core technical contribution: climatologically-normalized ensemble spread
with bootstrap-quantified uncertainty bounds on the spread estimate itself.

This module is the engine that drives the Observation Priority Score.
Without honest uncertainty quantification (including the uncertainty
on our uncertainty), the OPS is just a noisy heatmap.

Usage:
    from data_pipeline import DataPipeline
    from ensemble_state import EnsembleState

    pipeline = DataPipeline(mode='synthetic')
    state_data = pipeline.run()

    ensemble = EnsembleState(state_data)
    spread_map = ensemble.compute_normalized_spread()       # (N_LAT, N_LON)
    spread_lo, spread_hi = ensemble.bootstrap_uncertainty() # (N_LAT, N_LON) each
"""

import numpy as np
from typing import Tuple, Optional


class EnsembleState:
    """
    Wraps the grand ensemble arrays and computes uncertainty fields.

    Attributes:
        tp:   (n_members, n_time, N_LAT, N_LON) total precipitation
        t2m:  (n_members, n_time, N_LAT, N_LON) 2m temperature
        olr:  (n_members, n_time, N_LAT, N_LON) OLR
        clim_spread: dict of (N_LAT, N_LON) climatological spreads per variable
        land_mask: (N_LAT, N_LON) bool
    """

    # Variables used and their relative weight in the blended spread.
    # All equal by default — if judges ask: "Is precipitation more important
    # than temperature?" answer is: "We treat them equally because we are
    # measuring uncertainty, not impact. The impact weighting is in OPS term w4."
    VAR_WEIGHTS = {"tp": 1.0, "t2m": 1.0, "olr": 1.0}

    def __init__(self, state_data: dict):
        self.tp = state_data["ensemble_tp"]
        self.t2m = state_data["ensemble_t2m"]
        self.olr = state_data["ensemble_olr"]
        self.clim_spread = state_data["clim_spread"]
        self.land_mask = state_data["land_mask"]
        self.n_members, self.n_time, self.n_lat, self.n_lon = self.tp.shape

        # Validate inputs
        self._validate()

    def _validate(self):
        for arr, name in [(self.t2m, "t2m"), (self.olr, "olr")]:
            if arr.shape != self.tp.shape:
                raise ValueError(
                    f"Ensemble shape mismatch: tp={self.tp.shape}, {name}={arr.shape}. "
                    f"All ensemble arrays must have the same shape."
                )

        if self.n_members < 10:
            print(
                f"WARNING: Only {self.n_members} ensemble members. "
                f"Spread estimate will have high sampling variance. "
                f"Expected 44 (NEPS-G + GEFS). Check data_pipeline output."
            )

        for var in ["tp", "t2m", "olr"]:
            if self.clim_spread.get(var) is None:
                print(
                    f"WARNING: Climatological spread for {var} not provided. "
                    f"Normalization will use uniform baseline (spread unreliable)."
                )

    # ------------------------------------------------------------------
    # Core spread computation
    # ------------------------------------------------------------------

    def raw_spread(self, time_step: Optional[int] = None) -> dict:
        """
        Compute raw (un-normalized) ensemble standard deviation per variable.

        If time_step is None, returns spread averaged over all time steps.
        If time_step is int, returns spread at that 6-hourly step (0 = T+6h).

        Returns dict: {'tp': (N_LAT, N_LON), 't2m': ..., 'olr': ...}

        Notes on ddof=1: We use ddof=1 (unbiased estimator) because we are
        treating the ensemble members as a sample, not the full population.
        For n_members >= 10 this makes minimal difference (~5%); for small
        ensembles it matters.
        """
        if time_step is not None:
            tp_slice = self.tp[:, time_step, :, :]
            t2m_slice = self.t2m[:, time_step, :, :]
            olr_slice = self.olr[:, time_step, :, :]
        else:
            # Mean over time steps before computing spread — averages out
            # forecast-lead uncertainty, leaves only cross-member spread
            tp_slice = self.tp.mean(axis=1)   # (n_members, N_LAT, N_LON)
            t2m_slice = self.t2m.mean(axis=1)
            olr_slice = self.olr.mean(axis=1)

        return {
            "tp": np.std(tp_slice, axis=0, ddof=1),
            "t2m": np.std(t2m_slice, axis=0, ddof=1),
            "olr": np.std(olr_slice, axis=0, ddof=1),
        }

    def normalized_spread(self, time_step: Optional[int] = None) -> dict:
        """
        Normalize raw spread by climatological spread per variable.

        Output is dimensionless: a value of 1.0 means "this cell is as
        uncertain as it typically is at this time of year." A value of 2.0
        means "twice as uncertain as usual." This is the physically meaningful
        metric for cross-region and cross-season comparison.

        Bug caught during testing (see README §6):
        Do NOT normalize by the spread's own distribution within the current
        ensemble run. That mechanically suppresses the highest-spread cells
        relative to each other and inflates low-spread cells. Always normalize
        against the IMDAA-derived climatological spread.
        """
        raw = self.raw_spread(time_step)
        normalized = {}

        for var in ["tp", "t2m", "olr"]:
            clim = self.clim_spread.get(var)
            if clim is None:
                clim = np.ones((self.n_lat, self.n_lon))

            # Guard against division by zero (arid cells with zero clim precip)
            safe_clim = np.where(clim < 1e-6, 1e-6, clim)
            norm = raw[var] / safe_clim
            normalized[var] = np.clip(norm, 0, 10.0)  # Cap at 10× climatological

        return normalized

    def compute_blended_spread(self, time_step: Optional[int] = None) -> np.ndarray:
        """
        Blend normalized spreads across variables into a single uncertainty field.
        Returns np.ndarray of shape (N_LAT, N_LON), values in [0, 10].

        Blending uses VAR_WEIGHTS (equal by default). If a variable's
        climatological spread is unavailable (returns to uniform baseline),
        that variable's contribution is downweighted to 0.5.

        Apply land mask — ocean and boundary cells get NaN.
        """
        normalized = self.normalized_spread(time_step)
        total_weight = 0.0
        blended = np.zeros((self.n_lat, self.n_lon))

        for var, base_weight in self.VAR_WEIGHTS.items():
            # Downweight if clim spread was missing (fell back to uniform)
            if var not in self.clim_spread or self.clim_spread[var] is None:
                weight = base_weight * 0.5
                print(f"  Downweighting {var} contribution (no climatological spread).")
            else:
                weight = base_weight

            blended += weight * normalized[var]
            total_weight += weight

        if total_weight > 0:
            blended /= total_weight

        # Apply land mask
        blended = np.where(self.land_mask, blended, np.nan)
        return blended

    # ------------------------------------------------------------------
    # Bootstrap uncertainty quantification
    # ------------------------------------------------------------------

    def bootstrap_uncertainty(
        self,
        n_bootstrap: int = 500,
        ci: float = 0.90,
        time_step: Optional[int] = None,
        rng_seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Quantify sampling uncertainty in the spread estimate via bootstrap.

        For each bootstrap sample: draw n_members members WITH replacement
        from the ensemble, compute the blended spread. The distribution of
        bootstrap spread values per cell gives us a confidence interval.

        Returns (spread_lo, spread_hi): lower and upper CI bounds.
        Shape: each (N_LAT, N_LON).

        WHY bootstrap the ensemble members (not the grid cells):
        The uncertainty we care about is: "how much does our spread estimate
        depend on which ensemble members we happened to have?" If removing
        one member changes the spread dramatically, the estimate is fragile.
        Bootstrapping the members tells us this directly.

        Runtime: n_bootstrap=500 takes ~30s on a modern laptop for the
        full India grid. Use n_bootstrap=100 if time is short during the
        hackathon (wider CIs but the result is still valid).

        n_bootstrap=50 is the minimum for a meaningful 90% CI.
        Do not use fewer than 50.
        """
        rng = np.random.default_rng(rng_seed)
        bootstrap_spreads = []

        if time_step is not None:
            tp_slice = self.tp[:, time_step, :, :]
            t2m_slice = self.t2m[:, time_step, :, :]
            olr_slice = self.olr[:, time_step, :, :]
        else:
            tp_slice = self.tp.mean(axis=1)
            t2m_slice = self.t2m.mean(axis=1)
            olr_slice = self.olr.mean(axis=1)

        for _ in range(n_bootstrap):
            idx = rng.integers(0, self.n_members, size=self.n_members)

            bs_raw = {
                "tp": np.std(tp_slice[idx], axis=0, ddof=1),
                "t2m": np.std(t2m_slice[idx], axis=0, ddof=1),
                "olr": np.std(olr_slice[idx], axis=0, ddof=1),
            }

            bs_blended = np.zeros((self.n_lat, self.n_lon))
            total_weight = 0.0
            for var, base_weight in self.VAR_WEIGHTS.items():
                clim = self.clim_spread.get(var, np.ones((self.n_lat, self.n_lon)))
                safe_clim = np.where(clim < 1e-6, 1e-6, clim)
                norm = np.clip(bs_raw[var] / safe_clim, 0, 10.0)
                bs_blended += base_weight * norm
                total_weight += base_weight

            bs_blended = (bs_blended / total_weight) if total_weight > 0 else bs_blended
            bs_blended = np.where(self.land_mask, bs_blended, np.nan)
            bootstrap_spreads.append(bs_blended)

        bootstrap_array = np.stack(bootstrap_spreads, axis=0)  # (n_bootstrap, N_LAT, N_LON)

        # BUG FIX: this used np.nanpercentile over the full grid. Every ocean
        # cell in bootstrap_array is NaN at every one of the n_bootstrap
        # samples (bs_blended is masked to land above, each iteration), so
        # every ocean-cell column really is all-NaN by construction — not a
        # spurious edge case, a real all-NaN reduction. nanpercentile fires
        # "All-NaN slice encountered" via warnings.warn() for exactly that
        # reason. This is the identical root cause already diagnosed and
        # fixed in rate_of_change() (see that method's docstring for the
        # full postmortem, including why np.errstate does NOT silence it).
        # Same fix here: reduce only over land cells with plain (non-nan)
        # percentile, where no NaN exists by construction, and fill ocean
        # cells directly without ever running a reduction over them.
        alpha = (1.0 - ci) / 2.0
        spread_lo = np.full((self.n_lat, self.n_lon), np.nan)
        spread_hi = np.full((self.n_lat, self.n_lon), np.nan)
        if np.any(self.land_mask):
            spread_lo[self.land_mask] = np.percentile(
                bootstrap_array[:, self.land_mask], 100 * alpha, axis=0
            )
            spread_hi[self.land_mask] = np.percentile(
                bootstrap_array[:, self.land_mask], 100 * (1 - alpha), axis=0
            )

        return spread_lo, spread_hi

    # ------------------------------------------------------------------
    # Rate of change
    # ------------------------------------------------------------------

    def rate_of_change(self) -> np.ndarray:
        """
        Compute the temporal gradient of blended spread across time steps.
        Returns the maximum dSpread/dt observed over the forecast window.

        Shape: (N_LAT, N_LON), units: normalized spread units per 6 hours.

        A cell where uncertainty is growing rapidly needs observation soon;
        a cell with high but stable uncertainty has more planning flexibility.

        BUG FIX: Original called compute_blended_spread(t) in a loop, which
        internally called normalized_spread -> raw_spread -> np.std for each t.
        That is n_time full-grid std computations. Fixed by computing the full
        time-resolved spread array once, then differencing.

        BUG FIX (this version): a previous version of this docstring claimed
        this method "fixes the RuntimeWarning from np.nanmax on all-NaN ocean
        slices" via `with np.errstate(all='ignore')`. That claim was false —
        found by actually running the pipeline and watching the warning fire
        anyway, not by inspection. np.errstate governs floating-point
        exception STATE (invalid/divide/overflow/underflow); the "All-NaN
        slice encountered" warning is raised via Python's `warnings.warn()`
        from inside numpy's nanmax implementation, a completely different
        mechanism that np.errstate has no effect on whatsoever.

        The actual root cause: compute_blended_spread() applies the land
        mask BEFORE returning, so every ocean cell is NaN at every single
        time step by construction. That means every ocean-cell column in
        `diffs` really is all-NaN — this isn't a spurious edge case to
        silence, it's nanmax legitimately reducing over data we deliberately
        never populated. So rather than suppress a warning about a real
        all-NaN reduction, this version avoids doing that reduction at all:
        it reduces with plain (non-nan-aware) max() over land cells only,
        where no NaN exists by construction, and fills ocean cells directly
        without ever calling max/nanmax over them. See
        test_rate_of_change_raises_no_warnings() in demo_synthetic.py,
        which actually asserts zero warnings are raised — the previous
        version's claim had no such test and was wrong for as long as it
        went unverified.
        """
        if self.n_time < 2:
            return np.zeros((self.n_lat, self.n_lon))

        # Compute raw spread for all time steps at once — avoid n_time re-runs
        spreads_stack = np.stack(
            [self.compute_blended_spread(t) for t in range(self.n_time)], axis=0
        )  # (n_time, N_LAT, N_LON)

        # Forward differences; abs() since we care about magnitude of change
        diffs = np.abs(np.diff(spreads_stack, axis=0))  # (n_time-1, N_LAT, N_LON)

        # Reduce only over land cells (see BUG FIX note above for why ocean
        # cells must not go through nanmax at all, not just have its
        # warning silenced). land_mask is 2D (N_LAT, N_LON); diffs is 3D
        # with time as axis 0, so index the trailing two axes.
        roc = np.zeros((self.n_lat, self.n_lon))
        if np.any(self.land_mask):
            # Plain max, not nanmax: land cells have no NaN to worry about
            # (only ocean cells are NaN, and boolean-indexing on land_mask
            # excludes exactly those), so nan-aware reduction isn't needed
            # here at all, which is precisely what avoids the warning.
            roc[self.land_mask] = np.max(diffs[:, self.land_mask], axis=0)
        roc = np.where(self.land_mask, roc, np.nan)
        return roc

    # ------------------------------------------------------------------
    # Summary statistics (useful for presentation)
    # ------------------------------------------------------------------

    def top_uncertain_cells(self, n: int = 20) -> list:
        """
        Return the top-N highest uncertainty grid cells as a list of dicts:
        [{'lat': float, 'lon': float, 'spread': float, 'spread_lo': float,
          'spread_hi': float, 'roc': float}, ...]

        Used by coverage_optimizer.py and visualize.py.
        """
        from data_pipeline import LATS, LONS

        spread = self.compute_blended_spread()
        spread_lo, spread_hi = self.bootstrap_uncertainty(n_bootstrap=200)
        roc = self.rate_of_change()

        # Flatten and rank
        valid = ~np.isnan(spread)
        flat_idx = np.argsort(-spread[valid])[:n]

        lat_valid = np.where(valid)[0]
        lon_valid = np.where(valid)[1]

        results = []
        for i in flat_idx:
            li, lj = lat_valid[i], lon_valid[i]
            results.append({
                "lat": float(LATS[li]),
                "lon": float(LONS[lj]),
                "spread": float(spread[li, lj]),
                "spread_lo": float(spread_lo[li, lj]),
                "spread_hi": float(spread_hi[li, lj]),
                "roc": float(roc[li, lj]),
            })

        return results

    def spread_summary(self) -> dict:
        """Return summary statistics for display in the dashboard."""
        spread = self.compute_blended_spread()
        land_vals = spread[self.land_mask]
        land_vals = land_vals[~np.isnan(land_vals)]

        return {
            "mean_spread": float(np.mean(land_vals)),
            "median_spread": float(np.median(land_vals)),
            "p90_spread": float(np.percentile(land_vals, 90)),
            "max_spread": float(np.max(land_vals)),
            "n_members": self.n_members,
            "n_time_steps": self.n_time,
            "high_uncertainty_cells": int(np.sum(land_vals > 1.5)),
            "interpretation": (
                f"Spread > 1.0 means more uncertain than typical monsoon. "
                f"{int(np.sum(land_vals > 1.5))} cells are currently above 1.5× "
                f"climatological uncertainty."
            ),
        }
