"""
water_resource_brief.py — Water Resource Bulletin (Output F).

WHY THIS FILE EXISTS
---------------------
PS05 names "water resource management" explicitly as a climate-sensitive
sector application. Before this file, ORBIT-MIND ingested CWC river-stage
data only as a flood-tasking input (w6 in OPSCalculator) — a point
reading of channel level, useful for "is this gauge about to flood," not
"how much water does this reservoir have." This module reads the
reservoir-storage stream sector_data_pipeline.py added (a different CWC
product — impoundment volume vs Full Reservoir Level, not channel stage)
and produces the first water-resource-facing output in the codebase.

TWO OPPOSITE RISKS FROM THE SAME NUMBER, NOT CONFLATED: a reservoir's
current_pct_of_frl drives two different advisories depending on direction:
  - LOW storage (< LOW_STORAGE_THRESHOLD_PCT)  -> supply-stress risk:
    conserve, prioritize drinking water over irrigation/hydropower draw.
  - HIGH storage during monsoon months (>= HIGH_STORAGE_THRESHOLD_PCT,
    June-September) -> controlled-release risk: downstream gauge
    stations and SDMA should expect scheduled releases, which is exactly
    the Chungthang/Sikkim-GLOF-adjacent failure mode this codebase
    already treats carefully elsewhere (see data_pipeline.py's
    MAJOR_DAMS_FALLBACK note on Chungthang). This module does not predict
    dam failure or recommend a release schedule — it flags reservoirs
    where a human operator should be reviewing one.

Zero extra hazard computation, same discipline as anticipatory_action.py
and agri_advisory.py.
"""

from datetime import datetime, timezone
from typing import Optional

RECIPIENTS = [
    "State Water Resources Department (advisory)",
    "Central Water Commission — Reservoir Operations (reference framing only; "
    "this is not a feed into CWC's actual reservoir bulletin)",
]

LOW_STORAGE_THRESHOLD_PCT = 20.0    # below this: supply-stress advisory
HIGH_STORAGE_THRESHOLD_PCT = 90.0   # at/above this in monsoon months: release-review advisory
MONSOON_MONTHS = (6, 7, 8, 9)


def _classify(pct_of_frl: float, month: int) -> Optional[str]:
    """Returns 'low_storage', 'high_storage', or None (no flag)."""
    if pct_of_frl < LOW_STORAGE_THRESHOLD_PCT:
        return "low_storage"
    if pct_of_frl >= HIGH_STORAGE_THRESHOLD_PCT and month in MONSOON_MONTHS:
        return "high_storage"
    return None


def _advisory_text(flag: str, pct_of_frl: float) -> str:
    if flag == "low_storage":
        return (
            f"Storage at {pct_of_frl:.1f}% of Full Reservoir Level — below the "
            f"{LOW_STORAGE_THRESHOLD_PCT:.0f}% supply-stress threshold. Recommend "
            "prioritizing drinking-water allocation over irrigation/hydropower draw; "
            "review conservation measures for downstream command area."
        )
    if flag == "high_storage":
        return (
            f"Storage at {pct_of_frl:.1f}% of Full Reservoir Level during the monsoon "
            f"season (at/above the {HIGH_STORAGE_THRESHOLD_PCT:.0f}% review threshold). "
            "Recommend operator review of controlled-release schedule; advise downstream "
            "CWC gauge stations and SDMA control rooms of possible scheduled releases. "
            "This module does not predict dam failure or recommend a specific release rate."
        )
    return "No storage-threshold flag."


def generate_brief(
    reservoirs: list,
    month: int,
    timestamp: Optional[datetime] = None,
) -> dict:
    """
    Build the Water Resource Bulletin from the twin's reservoir data.

    Args:
        reservoirs: list of {"name","lat","lon","capacity_bcm",
                    "current_pct_of_frl"} from
                    sector_data_pipeline.fetch_reservoir_storage() /
                    TwinState (reservoirs_raw is not persisted in
                    TwinState's array fields — it's a list of dicts, kept
                    external to TwinState the same way tasking_list and
                    ops attribution are kept external to it; the
                    reservoir_margin GRID is what's persisted).
        month:      1-12, drives the monsoon-season high-storage check.
        timestamp:  defaults to now (UTC).

    Returns a dict:
        {
          "title", "generated_at", "month_used_for_monsoon_check",
          "flagged": [ {name, lat, lon, current_pct_of_frl, capacity_bcm,
                        flag, advisory}, ... ],
          "recipients", "human_authority_note",
        }
    Reservoirs with no threshold flag are omitted from "flagged" (this is
    a bulletin of what needs review, not a full status dump of all 15).
    """
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).replace(tzinfo=None)
    if not (1 <= month <= 12):
        raise ValueError(f"month must be 1-12, got {month}")

    flagged = []
    for r in reservoirs:
        flag = _classify(r["current_pct_of_frl"], month)
        if flag is None:
            continue
        flagged.append({
            "name": r["name"],
            "lat": r["lat"],
            "lon": r["lon"],
            "current_pct_of_frl": r["current_pct_of_frl"],
            "capacity_bcm": r["capacity_bcm"],
            "flag": flag,
            "advisory": _advisory_text(flag, r["current_pct_of_frl"]),
        })

    # Most urgent first: lower storage sorts first within low_storage,
    # higher storage sorts first within high_storage; low_storage listed
    # before high_storage since drinking-water supply risk is treated as
    # the more time-critical of the two for this bulletin's audience.
    flagged.sort(key=lambda f: (
        0 if f["flag"] == "low_storage" else 1,
        f["current_pct_of_frl"] if f["flag"] == "low_storage" else -f["current_pct_of_frl"],
    ))

    return {
        "title": f"ORBIT-MIND Water Resource Bulletin — {timestamp.strftime('%Y-%m-%d %H:%M UTC')}",
        "generated_at": timestamp.isoformat(),
        "month_used_for_monsoon_check": month,
        "flagged": flagged,
        "recipients": RECIPIENTS,
        "human_authority_note": (
            "Advisory only. Reservoir operators and State Water Resources "
            "Departments retain full decision authority over release schedules; "
            "ORBIT-MIND does not issue binding guidance and does not model dam "
            "structural safety."
        ),
    }


def print_brief(brief: dict):
    """Human-readable console rendering, mirroring anticipatory_action.py's
    print_brief() style."""
    print("\n" + "=" * 80)
    print(brief["title"])
    print("=" * 80)
    if not brief["flagged"]:
        print("\n  No reservoirs crossed a storage-review threshold this run.")
    for f in brief["flagged"]:
        print(f"\n{f['name']} ({f['lat']:.2f}°N, {f['lon']:.2f}°E) — capacity {f['capacity_bcm']} BCM")
        print(f"  Storage: {f['current_pct_of_frl']:.1f}% of FRL  [{f['flag']}]")
        print(f"  Advisory: {f['advisory']}")
    print("\nRecipients:")
    for r in brief["recipients"]:
        print(f"  - {r}")
    print(f"\n  {brief['human_authority_note']}")
    print("=" * 80)
