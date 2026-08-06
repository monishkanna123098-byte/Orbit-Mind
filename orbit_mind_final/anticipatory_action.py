"""
anticipatory_action.py — NDMA Anticipatory Action Brief (Improvement 5).

ORBIT-MIND 1.0 had one output (NRSC tasking list) for one user. This
module adds the second output the original improvement spec asked for:
the same OPS computation, re-rendered for NDMA's Anticipatory Action
framework — top-N highest-priority zones, WHY each is high-priority
(driver attribution from ops_calculator.compute(..., return_attribution=True)),
what satellite action was taken (cross-referenced against
coverage_optimizer's tasking list via the covered_cells field), and a
recommended NDMA action.

Zero extra computation, exactly as specified: this module does not
compute anything ops_calculator.py and coverage_optimizer.py haven't
already computed. It only selects, ranks, attributes, and formats.

ONE THING THIS MODULE DOES NOT DO: decide what "NDRF standby" or "SDMA
alert" should actually mean operationally, or who is authorized to issue
it. The "recommended_action" strings below are illustrative phrasing for
a hackathon demo, not a claim about NDMA's actual decision authority or
process. Say that out loud if asked.
"""

from datetime import datetime, timezone
from typing import List, Optional

import numpy as np

from data_pipeline import LATS, LONS, N_LAT, N_LON, LAND_MASK


# Driver term -> human-readable label, in the order attribution keys appear
DRIVER_LABELS = {
    "w1_spread":  "High ensemble forecast spread",
    "w2_gap":     "Long observation gap",
    "w3_roc":     "Rapidly changing forecast",
    "w4_pop":     "High population exposure",
    "w5_imd":     "IMD Heavy Rainfall Warning",
    "w6_cwc":     "CWC river gauge at/above warning level",
    "w7_glacial": "Proximity to NDMA-flagged glacial lake (PDGL)",
    "w8_infra":   "Upstream of major dam / hydropower infrastructure",
    "w9_nowcast": "AI nowcaster–ensemble disagreement (GraphCast vs NEPS-G)",  # NEW
}
AMPLIFIER_LABELS = {
    "gsi_amp_factor":    "GSI Very/High landslide susceptibility terrain",
    "deform_amp_factor": "NISAR InSAR: active slope deformation detected",
}

RECIPIENTS = [
    "NRSC Emergency Imaging Cell (tasking list)",
    "NDMA Operations Centre (this Anticipatory Action Brief)",
    "State SDMA control rooms (via NDMA)",
]


def _top_drivers(attribution: dict, li: int, lj: int, max_drivers: int = 3) -> List[str]:
    """
    Rank the six base-term contributions (not the amplifiers) by weighted
    magnitude at one cell, return the top `max_drivers` as human labels.
    Amplifiers are reported separately (they're "why the score is boosted",
    not "why the score is non-zero" — a 0 base score amplified by 1.3x is
    still 0, so amplifiers aren't drivers in their own right).
    """
    base_keys = ["w1_spread", "w2_gap", "w3_roc", "w4_pop", "w5_imd", "w6_cwc",
                 "w7_glacial", "w8_infra", "w9_nowcast"]  # all nine terms
    contribs = [(k, attribution[k][li, lj]) for k in base_keys
                if not np.isnan(attribution[k][li, lj])]
    contribs.sort(key=lambda x: -x[1])
    drivers = [DRIVER_LABELS[k] for k, v in contribs[:max_drivers] if v > 0.01]

    for amp_key, label in AMPLIFIER_LABELS.items():
        factor = attribution.get(amp_key)
        if factor is not None and not np.isnan(factor[li, lj]) and factor[li, lj] > 1.01:
            drivers.append(f"{label} (x{factor[li, lj]:.2f})")

    return drivers if drivers else ["No single dominant driver (diffuse elevated risk)"]


def _find_tasked_pass(li: int, lj: int, tasking_list: List[dict]) -> Optional[dict]:
    """Find the highest-ranked tasked pass (lowest 'rank') whose covered_cells
    includes this cell, if any. O(n_passes) per cell — fine at top-5/top-10 scale."""
    candidates = [t for t in tasking_list if (li, lj) in t.get("covered_cells", [])]
    if not candidates:
        return None
    return min(candidates, key=lambda t: t["rank"])


def generate_brief(
    ops_map: np.ndarray,
    attribution: dict,
    tasking_list: List[dict],
    top_n: int = 5,
    timestamp: Optional[datetime] = None,
) -> dict:
    """
    Build the Anticipatory Action Brief.

    Args:
        ops_map:       (N_LAT, N_LON), from OPSCalculator.compute(...).
        attribution:   dict, from OPSCalculator.compute(..., return_attribution=True).
        tasking_list:  output of CoverageOptimizer.solve_greedy()/solve_lp() —
                       used only to cross-reference satellite action; this
                       function does not re-run or alter tasking.
        top_n:         number of zones to include (spec default: 5).
        timestamp:     defaults to now (UTC).

    Returns a dict matching the Improvement 5 schema:
        {
          "title": str,
          "generated_at": str,
          "zones": [ { "rank", "lat", "lon", "ops", "ops_percentile",
                       "drivers": [str], "satellite_action": str,
                       "recommended_action": str }, ... ],
          "recipients": [str, ...],
        }
    """
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).replace(tzinfo=None)

    flat = np.where(LAND_MASK, ops_map, np.nan).ravel()
    valid = ~np.isnan(flat)
    n_valid = int(valid.sum())
    order = np.argsort(-np.where(valid, flat, -np.inf))[:top_n]

    # Percentile rank: what fraction of land cells does this OPS value exceed?
    sorted_vals = np.sort(flat[valid])

    def percentile_of(v):
        if n_valid == 0:
            return 0.0
        rank = np.searchsorted(sorted_vals, v, side="left")
        return 100.0 * rank / n_valid

    zones = []
    for rank, idx in enumerate(order, start=1):
        li, lj = np.unravel_index(idx, (N_LAT, N_LON))
        ops_val = float(flat[idx])
        pct = percentile_of(ops_val)

        drivers = _top_drivers(attribution, li, lj)
        tasked = _find_tasked_pass(li, lj, tasking_list)
        if tasked is not None:
            sat_action = (f"{tasked['satellite']} ({tasked['sensor']}) tasked, "
                          f"pass at {tasked['utc_start']}, rank #{tasked['rank']} in tasking list.")
        else:
            sat_action = ("No pass currently tasked to this cell within the planning "
                           "window — flagging for manual scheduler review.")

        if pct >= 98:
            rec_action = "NDRF pre-position recommended; SDMA alert."
        elif pct >= 90:
            rec_action = "SDMA alert recommended; monitor for escalation."
        else:
            rec_action = "Monitor; no immediate action threshold crossed."

        zones.append({
            "rank": rank,
            "lat": float(LATS[li]),
            "lon": float(LONS[lj]),
            "ops": round(ops_val, 4),
            "ops_percentile": round(pct, 1),
            "drivers": drivers,
            "satellite_action": sat_action,
            "recommended_action": rec_action,
        })

    return {
        "title": f"ORBIT-MIND High-Risk Zone Bulletin — {timestamp.strftime('%Y-%m-%d %H:%M UTC')}",
        "generated_at": timestamp.isoformat(),
        "zones": zones,
        "recipients": RECIPIENTS,
        "human_authority_note": (
            "All recommendations require review and authorization by the "
            "relevant authority before action. ORBIT-MIND is a decision "
            "support tool, not an autonomous command system."
        ),
    }


def print_brief(brief: dict):
    """Human-readable console rendering, mirroring CoverageOptimizer.print_tasking_list()'s style."""
    print("\n" + "=" * 80)
    print(brief["title"])
    print("=" * 80)
    for z in brief["zones"]:
        print(f"\nZone {z['rank']}: ({z['lat']:.2f}°N, {z['lon']:.2f}°E)")
        print(f"  OPS: {z['ops']:.3f} (top {100 - z['ops_percentile']:.1f}% nationally)")
        print(f"  Drivers: {'; '.join(z['drivers'])}")
        print(f"  Satellite action: {z['satellite_action']}")
        print(f"  Recommended NDMA action: {z['recommended_action']}")
    print("\nRecipients:")
    for r in brief["recipients"]:
        print(f"  - {r}")
    print(f"\n  NOTE: {brief.get('human_authority_note', '')}")
    print("=" * 80)
