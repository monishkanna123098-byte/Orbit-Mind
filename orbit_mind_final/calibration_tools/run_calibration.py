"""
run_calibration.py — run calibrate_weights() on the calibration set
(events 1-8, per ops_calculator.calibrate_weights()'s own docstring split),
using whichever of those 8 you've actually prepared with derive_event_maps.py.

Deliberately does NOT touch the holdout events (9-12) — those are only
ever loaded by evaluate_holdout_recall.py, so there's no way to
accidentally leak holdout signal into the weight search.

USAGE:
    python run_calibration.py --data-dir calibration_data \
        --provenance real_partial_archive

    (use --provenance real_full_2018_2023_archive ONLY if every one of
    the 12 events in EVENT_ORDER below is prepared, calibration AND
    holdout both — see _VALID_PROVENANCE in ops_calculator.py for exactly
    what each value is allowed to mean downstream)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ops_calculator import calibrate_weights, _VALID_PROVENANCE

# Canonical event list and calibration/holdout split, copied verbatim from
# ops_calculator.calibrate_weights()'s docstring — events 1-8 calibrate,
# 9-12 holdout. event_id strings are this script's own convention (must
# match the folder names you gave derive_event_maps.py); rename here if
# you used different folder names.
EVENT_ORDER = [
    ("01_amphan_2020",           "calibration"),
    ("02_fani_2019",             "calibration"),
    ("03_uttarakhand_flash_2021", "calibration"),
    ("04_chennai_2021",          "calibration"),
    ("05_kerala_2018",           "calibration"),
    ("06_kerala_2021",           "calibration"),
    ("07_maharashtra_2021",      "calibration"),
    ("08_hp_2023",               "calibration"),
    ("09_uttarakhand_2022",      "holdout"),
    ("10_assam_2022",            "holdout"),
    ("11_rajasthan_cloudburst_2021", "holdout"),
    ("12_yaas_2021",             "holdout"),
]


def load_prepared_events(data_dir: Path, split: str):
    """Load whichever events for the given split have actually been
    prepared (i.e. have a spread_map.npy present) — skips the rest with a
    warning rather than failing, since partial collection is expected."""
    spread_maps, gap_maps, roc_maps, event_cells_list, loaded_ids = [], [], [], [], []
    for event_id, event_split in EVENT_ORDER:
        if event_split != split:
            continue
        ev_dir = data_dir / event_id
        if not (ev_dir / "spread_map.npy").exists():
            print(f"  SKIP {event_id}: not prepared yet (no spread_map.npy in {ev_dir})")
            continue
        spread_maps.append(np.load(ev_dir / "spread_map.npy"))
        gap_maps.append(np.load(ev_dir / "gap_map.npy"))
        roc_maps.append(np.load(ev_dir / "roc_map.npy"))
        cells = np.load(ev_dir / "event_cells.npy")
        event_cells_list.append([tuple(c) for c in cells])
        loaded_ids.append(event_id)
    return spread_maps, gap_maps, roc_maps, event_cells_list, loaded_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="calibration_data")
    ap.add_argument("--output", default="calibrated_weights.json")
    ap.add_argument("--provenance", required=True, choices=sorted(_VALID_PROVENANCE))
    ap.add_argument("--use-6d", action="store_true",
                     help="Only pass this if you have real IMD tier + CWC "
                          "gauge maps at T-24h for every prepared event. "
                          "Do not use it just because the flag exists.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    spread_maps, gap_maps, roc_maps, event_cells_list, loaded_ids = \
        load_prepared_events(data_dir, "calibration")

    n = len(spread_maps)
    print(f"\nLoaded {n}/8 calibration events: {loaded_ids}")
    if n < 6:
        print(f"WARNING: only {n} events prepared. calibrate_weights() itself "
              f"will warn again below — this is not a bug, it's a real "
              f"statistical-power limitation. Consider preparing more events "
              f"before trusting the result for a judge-facing claim.")
    if n == 0:
        print("No calibration events prepared yet. Run derive_event_maps.py "
              "for at least one event first. Exiting.")
        return

    if args.provenance == "real_full_2018_2023_archive" and n < 8:
        raise SystemExit(
            f"--provenance real_full_2018_2023_archive requires all 8 "
            f"calibration events prepared (found {n}). Use "
            f"--provenance real_partial_archive if this is a partial run — "
            f"do not override this check by editing it; it exists so the "
            f"weights file's provenance can't drift from what actually ran."
        )

    weights = calibrate_weights(
        historical_spread_maps=spread_maps,
        historical_gap_maps=gap_maps,
        historical_roc_maps=roc_maps,
        event_cells=event_cells_list,
        output_path=args.output,
        data_provenance=args.provenance,
    )

    print(f"\nCalibrated weights ({args.output}):")
    for k, v in weights.items():
        print(f"  {k}: {v}")
    print(f"\nThis is CALIBRATION-set recall/weights only. Now run "
          f"evaluate_holdout_recall.py against the 9-12 holdout events "
          f"before reporting any recall number to judges — the number "
          f"calibrate_weights() just optimized against is not a validation "
          f"number, it's what was fit to.")


if __name__ == "__main__":
    main()
