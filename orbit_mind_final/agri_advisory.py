"""
agri_advisory.py — Agricultural Advisory Brief (Output E).

WHY THIS FILE EXISTS
---------------------
PS05 names "agricultural planning" explicitly as a climate-sensitive
sector application the twin must connect to. Before this file, ORBIT-MIND
had exactly one application track (disaster tasking: GEO/LEO + NDMA
brief) and zero agriculture-facing output. This module is the first to
read the twin's drought_index / seasonal_outlook tracks (see
twin_state.py, sector_data_pipeline.py) and produce a district-scale
advisory in the spirit of NRSC/MNCFC's NADAMS agricultural-drought
program.

THIS IS NOT NADAMS. Say so if asked. NADAMS combines NDVI/NDWI/SASI
vegetation-stress indices from Resourcesat-2A/AWiFS with rainfall
deviation and a soil-moisture water-balance term. This module uses only
the rainfall-deficit piece (see sector_data_pipeline.py's module
docstring for the full gap list). It is a directional proxy, not a
validated operational product — the methodology_note field in every
brief this module produces says exactly that, not just this docstring.

Zero extra hazard computation, same discipline as anticipatory_action.py:
this module selects, ranks, and formats fields the twin already holds.
It does not decide what a "sowing delay" recommendation should mean
operationally or who is authorized to issue it — same
human-authority-note pattern as anticipatory_action.py.
"""

from datetime import datetime, timezone
from typing import Optional

import numpy as np

from data_pipeline import LATS, LONS, N_LAT, N_LON, LAND_MASK
from sector_data_pipeline import region_for_cell

RECIPIENTS = [
    "State Department of Agriculture & Farmers' Welfare (advisory)",
    "Mahalanobis National Crop Forecast Centre (MNCFC) — reference framing only; "
    "this is not a feed into MNCFC's actual NADAMS system.",
]

# (threshold, label) pairs, checked highest-first — see _severity().
_DROUGHT_SEVERITY_BANDS = [
    (0.65, "Severe"),
    (0.40, "Moderate"),
    (0.20, "Mild"),
    (0.00, "None"),
]

_ADVISORY_TEXT = {
    "Severe":   "Delay non-essential sowing; prioritize drought-tolerant/short-duration "
                "varieties; advise farmers to conserve irrigation water for standing crops.",
    "Moderate": "Recommend supplemental-irrigation scheduling review; monitor for further "
                "deficit before recommending a sowing-schedule change.",
    "Mild":     "No sowing-schedule change recommended; continue routine monitoring.",
    "None":     "No agricultural drought signal at this cell; routine monitoring.",
}


def _severity(value: float) -> str:
    for threshold, label in _DROUGHT_SEVERITY_BANDS:
        if value >= threshold:
            return label
    return "None"


def _advisory_text(severity: str, seasonal_category: Optional[str]) -> str:
    text = _ADVISORY_TEXT[severity]
    if seasonal_category == "below_normal":
        text += (
            " Seasonal outlook (IMD LRF/MMCFS — see sector_data_pipeline.py) favors "
            "below-normal rainfall for the remainder of the season in this region: "
            "treat this as a caution layered on the observed deficit, not a separate "
            "independent finding — the drought index already blends 20% of this same "
            "signal in (see compute_drought_index())."
        )
    return text


def generate_advisory(
    drought_index: np.ndarray,
    seasonal_outlook: Optional[dict] = None,
    top_n: int = 5,
    timestamp: Optional[datetime] = None,
) -> dict:
    """
    Build the Agricultural Advisory Brief from the twin's drought_index
    field and the seasonal outlook.

    Args:
        drought_index:    (N_LAT,N_LON) from TwinState.drought_index /
                           sector_data_pipeline.compute_drought_index().
        seasonal_outlook: dict from sector_data_pipeline.fetch_seasonal_outlook(),
                           used only to annotate WHY a zone is flagged, not
                           to change the ranking.
        top_n:            number of zones to include.
        timestamp:        defaults to now (UTC).

    Returns a dict:
        {
          "title", "generated_at", "methodology_note",
          "zones": [ {rank, lat, lon, drought_index, severity,
                      homogeneous_region, seasonal_outlook_category,
                      advisory}, ... ],
          "recipients", "human_authority_note",
        }
    Zones with drought_index <= 0 (or NaN) are never included, even if
    top_n asks for more — an empty brief for a wet month is correct, not
    a bug, and this function does not pad it with non-findings.
    """
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).replace(tzinfo=None)

    flat = np.where(LAND_MASK, drought_index, np.nan).ravel()
    valid = ~np.isnan(flat)
    n_valid = int(valid.sum())

    zones = []
    if n_valid > 0:
        order = np.argsort(-np.where(valid, flat, -np.inf))[:top_n]
        rank = 0
        for idx in order:
            val = float(flat[idx])
            if val <= 0.0 or np.isnan(val):
                continue
            rank += 1
            li, lj = np.unravel_index(idx, (N_LAT, N_LON))
            severity = _severity(val)
            region = region_for_cell(float(LATS[li]), float(LONS[lj]))
            seasonal_cat = (seasonal_outlook or {}).get(region, {}).get("most_likely_category")

            zones.append({
                "rank": rank,
                "lat": float(LATS[li]),
                "lon": float(LONS[lj]),
                "drought_index": round(val, 3),
                "severity": severity,
                "homogeneous_region": region,
                "seasonal_outlook_category": seasonal_cat,
                "advisory": _advisory_text(severity, seasonal_cat),
            })

    return {
        "title": f"ORBIT-MIND Agricultural Advisory Brief — {timestamp.strftime('%Y-%m-%d %H:%M UTC')}",
        "generated_at": timestamp.isoformat(),
        "methodology_note": (
            "drought_index is a simplified rainfall-deficit proxy (see "
            "sector_data_pipeline.py), NOT NRSC/MNCFC's NADAMS multi-index "
            "methodology (NDVI/NDWI/SASI + rainfall deviation + soil moisture). "
            "Treat as directional, not authoritative."
        ),
        "zones": zones,
        "recipients": RECIPIENTS,
        "human_authority_note": (
            "Advisory only. State Agriculture Departments and farmers retain full "
            "decision authority; ORBIT-MIND does not issue binding guidance."
        ),
    }


def print_advisory(brief: dict):
    """Human-readable console rendering, mirroring anticipatory_action.py's
    print_brief() style."""
    print("\n" + "=" * 80)
    print(brief["title"])
    print("=" * 80)
    print(f"  NOTE: {brief['methodology_note']}")
    if not brief["zones"]:
        print("\n  No agricultural drought signal above threshold this run.")
    for z in brief["zones"]:
        print(f"\nZone {z['rank']}: ({z['lat']:.2f}°N, {z['lon']:.2f}°E) — {z['homogeneous_region']}")
        print(f"  Drought index: {z['drought_index']:.3f}  ({z['severity']})")
        if z["seasonal_outlook_category"]:
            print(f"  Seasonal outlook: {z['seasonal_outlook_category']}")
        print(f"  Advisory: {z['advisory']}")
    print("\nRecipients:")
    for r in brief["recipients"]:
        print(f"  - {r}")
    print(f"\n  {brief['human_authority_note']}")
    print("=" * 80)
