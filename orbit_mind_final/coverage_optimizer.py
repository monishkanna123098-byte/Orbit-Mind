"""
coverage_optimizer.py — Greedy and LP-based observation tasking optimizer.

Given:
  - The OPS heatmap (N_LAT × N_LON)
  - A list of satellite passes over India (from orbital_mechanics.py)

Solve:
  For each pass, which sub-region should the satellite be tasked to observe
  in order to maximize total OPS covered across the 72-hour planning window?

Two solvers:
  1. Greedy (default): Fast, good approximation. O(n_passes × n_cells).
  2. LP relaxation: Formally optimal (binary coverage → continuous relaxation).
     Use if greedy gives a suspiciously low total OPS gain.

[Improvement 6] Monsoon SAR-first routing: during Jun-Sep, cells with
cloud_probability > 0.60 should not be tasked to optical sensors
(Cartosat-3, Resourcesat-2A) at all — only SAR (RISAT-1A, NISAR). The
underlying blocking mechanism (cloud_cover_map + each satellite's
cloud_limitation flag) already existed in 1.0; what's new is
apply_monsoon_routing() below, which builds the correct boolean mask from
a continuous cloud_probability field and the hard Jun-Sep / >0.60 rule
specified in Improvement 6, instead of leaving mask construction to the
caller. NISAR (cloud_limitation=False in orbital_mechanics.SATELLITES)
flows through the existing mechanism automatically — no optimizer change
needed for "NISAR is SAR-safe", only for "what counts as cloud-blocked".

Output: Ranked tasking list — one row per recommended observation window.
Each row is the information content a human scheduler needs to issue a task.
NOT "ISRO MOC format" — that would require knowing internal NRSC protocols.

Usage:
    from coverage_optimizer import CoverageOptimizer, apply_monsoon_routing

    cloud_mask = apply_monsoon_routing(cloud_probability_map, month=7)
    optimizer = CoverageOptimizer(ops_map, passes, cloud_cover_map=cloud_mask)
    tasking_list = optimizer.solve_greedy()
    optimizer.print_tasking_list(tasking_list)
"""

from datetime import datetime
from typing import List, Optional

import numpy as np

try:
    from scipy.optimize import linprog
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

from data_pipeline import LATS, LONS, N_LAT, N_LON, LAND_MASK
from orbital_mechanics import SATELLITES


# ---------------------------------------------------------------------------
# IMPROVEMENT 6 — Monsoon SAR-first routing
# ---------------------------------------------------------------------------

MONSOON_MONTHS = (6, 7, 8, 9)        # JJAS
MONSOON_CLOUD_BLOCK_THRESHOLD = 0.60  # exactly as specified


def apply_monsoon_routing(
    cloud_probability: np.ndarray,
    month: int,
    threshold: float = MONSOON_CLOUD_BLOCK_THRESHOLD,
) -> Optional[np.ndarray]:
    """
    Build the boolean cloud_cover_map CoverageOptimizer expects, per the
    hard monsoon rule: during June-September, any cell with
    cloud_probability > threshold gets optical sensors (cloud_limitation=True
    in orbital_mechanics.SATELLITES — currently Cartosat-3, Resourcesat-2A)
    blocked; SAR sensors (RISAT-1A, NISAR) are never blocked by this map
    regardless of month, since CoverageOptimizer only applies the mask to
    passes where cloud_limitation=True.

    Outside June-September, returns None (no monsoon-specific blocking —
    the optimizer behaves exactly as in 1.0, where cloud blocking, if any,
    is the caller's responsibility via a separately constructed map).

    Args:
        cloud_probability: (N_LAT, N_LON), values in [0, 1]. From
                            data_pipeline.synthetic_cloud_probability() or
                            (production) the real INSAT-3DS cloud-mask product.
        month: 1-12.
        threshold: defaults to the Improvement 6 spec value of 0.60.

    Returns:
        (N_LAT, N_LON) bool array (True = block optical here), or None.
    """
    if month not in MONSOON_MONTHS:
        return None
    blocked = np.where(np.isnan(cloud_probability), False, cloud_probability > threshold)
    return blocked


class CoverageOptimizer:
    """
    Assigns satellite passes to maximize total OPS covered.

    Args:
        ops_map:    (N_LAT, N_LON) float array, NaN over ocean.
        passes:     List of pass dicts from SatelliteScheduler.get_india_passes().
        cloud_cover_map: Optional (N_LAT, N_LON) bool array — True where cloud-covered.
                          If provided, optical passes (cloud_limitation=True) are blocked
                          from cloud-covered cells. RISAT-1A is unblocked.
    """

    def __init__(
        self,
        ops_map: np.ndarray,
        passes: List[dict],
        cloud_cover_map: Optional[np.ndarray] = None,
    ):
        self.ops = ops_map.copy()
        self.passes = passes
        self.cloud_cover = cloud_cover_map
        self.n_passes = len(passes)

        # Build effective OPS per cell per pass (zero if cloud blocks optical sensor)
        self._effective_ops = self._compute_effective_ops()

    def _compute_effective_ops(self) -> List[np.ndarray]:
        """
        For each pass, return a masked OPS map reflecting cloud blocking.
        RISAT-1A (SAR) is not blocked. Optical sensors are blocked over
        cloud-covered cells if cloud_cover_map is provided.
        """
        effective = []
        for p in self.passes:
            ops_p = self.ops.copy()

            if self.cloud_cover is not None and p.get("cloud_limitation", True):
                # Zero out cloud-covered cells for optical sensors
                ops_p = np.where(self.cloud_cover, 0.0, ops_p)

            # Also zero out ocean cells
            ops_p = np.where(LAND_MASK, ops_p, 0.0)
            ops_p = np.where(np.isnan(ops_p), 0.0, ops_p)
            effective.append(ops_p)

        return effective

    # ------------------------------------------------------------------
    # Greedy solver
    # ------------------------------------------------------------------

    def solve_greedy(self) -> List[dict]:
        """
        Greedy assignment: iterate passes in time order.
        For each pass, assign it to the highest-OPS target reachable
        within its Field of Regard (FoR), then mark those cells as covered
        (removing them from future passes' available targets).

        Limitation: greedy is not globally optimal. It may assign an early
        pass to a moderately-high OPS target while a later pass could have
        covered a much higher OPS target with equal cost. The LP relaxation
        below addresses this.

        Returns: List of assignment dicts, sorted by UTC time.
        """
        remaining_ops = self.ops.copy()
        remaining_ops = np.where(LAND_MASK, remaining_ops, np.nan)
        remaining_ops = np.where(np.isnan(remaining_ops), 0.0, remaining_ops)

        assignments = []
        # Sort passes by start time
        sorted_passes = sorted(enumerate(self.passes), key=lambda x: x[1]["start_time"])

        for orig_idx, p in sorted_passes:
            cells = p.get("cells_in_swath", [])
            if not cells:
                continue

            # Filter to cells with positive remaining OPS
            # and apply cloud blocking for this pass
            eff_ops = self._effective_ops[orig_idx]
            reachable_ops = [
                (li, lj, float(remaining_ops[li, lj] * (eff_ops[li, lj] > 0)))
                for li, lj in cells
                if remaining_ops[li, lj] > 0
            ]

            if not reachable_ops:
                continue

            # Best cell = highest remaining OPS
            best = max(reachable_ops, key=lambda x: x[2])
            best_li, best_lj, best_ops = best

            if best_ops <= 0:
                continue

            # Total OPS gain: sum of all cells in the swath that will be covered
            covered_cells = [(li, lj) for li, lj, _ in reachable_ops]
            ops_gain = sum(remaining_ops[li, lj] for li, lj in covered_cells)

            # Mark covered cells (set remaining OPS to zero)
            for li, lj in covered_cells:
                remaining_ops[li, lj] = 0.0

            assignments.append({
                "rank": 0,  # filled after sorting
                "satellite": p["satellite"],
                "sensor": p["sensor"],
                "cloud_safe": not p.get("cloud_limitation", True),
                "utc_start": p["start_time"].strftime("%Y-%m-%d %H:%M UTC"),
                "utc_end":   p["end_time"].strftime("%Y-%m-%d %H:%M UTC"),
                "duration_min": p["duration_minutes"],
                "center_lat": p["center_lat"],
                "center_lon": p["center_lon"],
                "swath_km": p["swath_km"],
                "n_cells_covered": len(covered_cells),
                "covered_cells": covered_cells,  # [(li,lj), ...] -- used by anticipatory_action.py
                                                  # to cross-reference which tasked pass covers a
                                                  # given high-OPS cell for the NDMA brief
                "ops_gain": round(ops_gain, 4),
                "peak_ops_cell": {
                    "lat": float(LATS[best_li]),
                    "lon": float(LONS[best_lj]),
                    "ops": round(best_ops, 4),
                },
                "note": self._generate_note(p, best_li, best_lj),
            })

        # Sort by OPS gain descending, assign rank
        assignments.sort(key=lambda a: -a["ops_gain"])
        for i, a in enumerate(assignments):
            a["rank"] = i + 1

        return assignments

    def solve_lp(self) -> List[dict]:
        """
        LP relaxation of the binary coverage problem.

        Binary formulation:
          Maximize Σ_j ops_j × y_j
          Subject to:
            Σ_i A_ij × x_i >= y_j  for each cell j  (cell j is covered if at least one assigned pass covers it)
            Σ_i x_i <= budget      (total passes budget — use all passes here)
            x_i ∈ {0, 1}          (relaxed to [0, 1] for LP)
            y_j ∈ {0, 1}          (relaxed to [0, 1])

        LP relaxation gives an upper bound on the optimal integer solution.
        In practice for sparse coverage (few passes, many cells), the
        greedy solution is often within 5–15% of LP optimal.

        Note: For the hackathon, greedy is usually sufficient and much faster.
        Only run LP if you have time and the greedy solution looks suboptimal.

        Returns same format as solve_greedy().
        """
        if not SCIPY_AVAILABLE:
            print("WARNING: SciPy not available. Falling back to greedy solver.")
            return self.solve_greedy()

        n = self.n_passes
        if n == 0:
            return []

        # Build coverage matrix: A[i, j] = 1 if pass i covers cell j
        land_cells = list(zip(*np.where(LAND_MASK)))
        m = len(land_cells)
        cell_idx = {(li, lj): k for k, (li, lj) in enumerate(land_cells)}

        # For large grids, LP becomes slow. Use a reduced set of top-OPS cells only.
        flat_ops = np.where(LAND_MASK, self.ops, 0.0)
        flat_ops = np.where(np.isnan(flat_ops), 0.0, flat_ops)
        top_k = min(500, m)  # limit to top-500 OPS cells for LP tractability
        top_k_idx = np.argsort(-flat_ops.ravel())[:top_k]
        top_cells = [(int(idx // N_LON), int(idx % N_LON)) for idx in top_k_idx]
        top_ops_vals = [float(flat_ops[li, lj]) for li, lj in top_cells]

        # A_matrix[i, j] = 1 if pass i covers top cell j
        A_matrix = np.zeros((n, top_k), dtype=float)
        for i, p in enumerate(self.passes):
            cells_set = set(p.get("cells_in_swath", []))
            for j, (li, lj) in enumerate(top_cells):
                if (li, lj) in cells_set and self._effective_ops[i][li, lj] > 0:
                    A_matrix[i, j] = 1.0

        # LP variables: x[i] ∈ [0,1] (pass assignment), y[j] ∈ [0,1] (cell coverage)
        # Maximize: Σ_j ops_j × y_j  → Minimize: -Σ_j ops_j × y_j
        # Variables: [x_0, ..., x_{n-1}, y_0, ..., y_{top_k-1}]

        n_vars = n + top_k
        c = np.zeros(n_vars)
        c[n:] = -np.array(top_ops_vals)  # minimize negative = maximize OPS

        # Constraint: A_matrix[i, :].T × x >= y
        # Rearranged: -A_matrix[i, :].T × x + y <= 0
        A_ub = np.zeros((top_k, n_vars))
        for j in range(top_k):
            A_ub[j, :n] = -A_matrix[:, j]
            A_ub[j, n + j] = 1.0
        b_ub = np.zeros(top_k)

        # Bounds: x_i ∈ [0,1], y_j ∈ [0,1]
        bounds = [(0, 1)] * n + [(0, 1)] * top_k

        result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

        if not result.success:
            print(f"LP solver failed: {result.message}. Falling back to greedy.")
            return self.solve_greedy()

        x_vals = result.x[:n]
        # Round x to binary: pass is assigned if x >= 0.5
        assigned_pass_indices = [i for i in range(n) if x_vals[i] >= 0.5]

        assignments = []
        for orig_idx in assigned_pass_indices:
            p = self.passes[orig_idx]
            cells = p.get("cells_in_swath", [])
            ops_gain = sum(
                float(self.ops[li, lj])
                for li, lj in cells
                if not np.isnan(self.ops[li, lj]) and self._effective_ops[orig_idx][li, lj] > 0
            )

            if ops_gain <= 0:
                continue

            all_vals = [
                (li, lj, float(self.ops[li, lj]))
                for li, lj in cells
                if not np.isnan(self.ops[li, lj])
            ]
            if all_vals:
                best_li, best_lj, best_ops = max(all_vals, key=lambda x: x[2])
            else:
                best_li, best_lj, best_ops = 0, 0, 0.0

            assignments.append({
                "rank": 0,
                "satellite": p["satellite"],
                "sensor": p["sensor"],
                "cloud_safe": not p.get("cloud_limitation", True),
                "utc_start": p["start_time"].strftime("%Y-%m-%d %H:%M UTC"),
                "utc_end":   p["end_time"].strftime("%Y-%m-%d %H:%M UTC"),
                "duration_min": p["duration_minutes"],
                "center_lat": p["center_lat"],
                "center_lon": p["center_lon"],
                "swath_km": p["swath_km"],
                "n_cells_covered": len(cells),
                "covered_cells": [(li, lj) for li, lj in cells if not np.isnan(self.ops[li, lj])],
                "ops_gain": round(ops_gain, 4),
                "peak_ops_cell": {
                    "lat": float(LATS[best_li]),
                    "lon": float(LONS[best_lj]),
                    "ops": round(best_ops, 4),
                },
                "note": self._generate_note(p, best_li, best_lj),
                "solver": "LP relaxation",
            })

        assignments.sort(key=lambda a: -a["ops_gain"])
        for i, a in enumerate(assignments):
            a["rank"] = i + 1

        return assignments

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    def _generate_note(self, pass_dict: dict, best_li: int, best_lj: int) -> str:
        """Generate a human-readable note for the tasking assignment.

        BUG FIX: was accessing pass_dict['duration_min'] but the key set by
        SatelliteScheduler.get_india_passes() is 'duration_minutes'. KeyError
        in every call to solve_greedy() that produced a valid assignment.
        """
        sat = pass_dict["satellite"]
        lat = LATS[best_li]
        lon = LONS[best_lj]

        cloud_note = ""
        if pass_dict.get("cloud_limitation", True):
            cloud_note = " [OPTICAL — verify cloud cover before tasking]"
        else:
            cloud_note = " [SAR — all-weather capable]"

        duration = pass_dict.get("duration_minutes", pass_dict.get("duration_min", 0.0))

        return (
            f"Peak OPS at ({lat:.2f}°N, {lon:.2f}°E). "
            f"{pass_dict['swath_km']:.0f} km swath, "
            f"{duration:.1f} min pass.{cloud_note}"
        )

    def print_tasking_list(self, tasking_list: List[dict], top_n: int = 10):
        """Print a formatted tasking list to stdout."""
        print("\n" + "=" * 80)
        print(f"ORBIT-MIND TASKING RECOMMENDATION — Top {min(top_n, len(tasking_list))} passes")
        print("=" * 80)
        print(f"{'Rank':<5} {'Satellite':<22} {'UTC Start':<22} {'OPS Gain':<12} {'Note'}")
        print("-" * 80)

        for a in tasking_list[:top_n]:
            print(
                f"{a['rank']:<5} {a['satellite']:<22} {a['utc_start']:<22} "
                f"{a['ops_gain']:<12.4f} {a['note']}"
            )

        print("=" * 80)
        total_gain = sum(a["ops_gain"] for a in tasking_list)
        baseline_ops = float(np.nansum(self.ops))
        reduction_pct = 100.0 * total_gain / baseline_ops if baseline_ops > 0 else 0
        print(f"Total OPS coverage gain: {total_gain:.4f}")
        print(f"Baseline total OPS (all land cells): {baseline_ops:.4f}")
        print(f"Estimated uncertainty reduction: {reduction_pct:.1f}%")
        print(
            "\nNOTE: OPS reduction estimate assumes full observation utility "
            "(no cloud blocking, no instrument downtime). Cloud-safe passes "
            "marked [SAR] are not subject to this caveat."
        )
