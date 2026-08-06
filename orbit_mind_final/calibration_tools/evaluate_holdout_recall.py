"""
evaluate_holdout_recall.py — the tool ops_calculator.calibrate_weights()'s
own docstring assumes exists ("evaluate recall on the holdout set
separately, report that number to judges") but that isn't actually
anywhere in this codebase. calibrate_weights() only ever sees the
calibration set; this script is the only place holdout events (9-12) are
ever loaded, and it never influences calibrated_weights.json in any way.

Deliberately reuses OPSCalculator.compute() — the same class every
production call site (run_pipeline.py, visualize.py, validate.py) uses —
rather than re-deriving the grid-search's internal recall formula. That
matters: this way "holdout recall" measures the thing that will actually
run at the finale, not a proxy that could quietly drift from it.

USAGE:
    python evaluate_holdout_recall.py --data-dir calibration_data \
        --weights ../calibrated_weights.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ops_calculator import OPSCalculator
from data_pipeline import N_LAT, N_LON, LAND_MASK

from run_calibration import EVENT_ORDER  # reuse the same canonical event list/split


def load_holdout_events(data_dir: Path):
    spread_maps, gap_maps, roc_maps, event_cells_list, loaded_ids = [], [], [], [], []
    for event_id, split in EVENT_ORDER:
        if split != "holdout":
            continue
        ev_dir = data_dir / event_id
        if not (ev_dir / "spread_map.npy").exists():
            print(f"  SKIP {event_id}: not prepared (no spread_map.npy in {ev_dir})")
            continue
        spread_maps.append(np.load(ev_dir / "spread_map.npy"))
        gap_maps.append(np.load(ev_dir / "gap_map.npy"))
        roc_maps.append(np.load(ev_dir / "roc_map.npy"))
        cells = np.load(ev_dir / "event_cells.npy")
        event_cells_list.append([tuple(c) for c in cells])
        loaded_ids.append(event_id)
    return spread_maps, gap_maps, roc_maps, event_cells_list, loaded_ids


def recall_at_threshold(ops_map: np.ndarray, affected_cells: list, threshold_pct: float) -> float:
    """
    Same definition calibrate_weights() uses: fraction of affected cells
    that fall in the top-(threshold_pct)% of LAND-cell OPS values.
    Ocean cells are excluded from the ranking entirely (set to -1, same
    as compute_recall in ops_calculator.py) so they can never occupy a
    top-k slot.
    """
    ops = np.where(LAND_MASK, ops_map, -1)
    n_land = int(LAND_MASK.sum())
    threshold_k = max(1, int(n_land * threshold_pct / 100.0))

    flat_ops = ops.ravel()
    top_k_idx = set(np.argsort(-flat_ops)[:threshold_k])

    if not affected_cells:
        return float("nan")
    n_recalled = sum(
        1 for (li, lj) in affected_cells
        if np.ravel_multi_index((int(li), int(lj)), (N_LAT, N_LON)) in top_k_idx
    )
    return n_recalled / len(affected_cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="calibration_data")
    ap.add_argument("--weights", default="../calibrated_weights.json")
    ap.add_argument("--threshold-pct", type=float, default=20.0,
                     help="Must match the recall_threshold_pct calibrate_weights() "
                          "was run with, or this isn't measuring the same thing "
                          "it was optimized for. Default matches calibrate_weights()'s "
                          "own default.")
    ap.add_argument("--gap-tau-hours", type=float, default=24.0,
                     help="Must match what calibrate_weights() was run with.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    spread_maps, gap_maps, roc_maps, event_cells_list, loaded_ids = load_holdout_events(data_dir)

    n = len(spread_maps)
    print(f"\nLoaded {n}/4 holdout events: {loaded_ids}")
    if n == 0:
        print("No holdout events prepared. Nothing to evaluate. Exiting.")
        return
    if n < 4:
        print(f"NOTE: only {n}/4 holdout events prepared. The recall number below "
              f"is real for those {n} events, but is a smaller, noisier sample "
              f"than the full holdout set — say so if you report it.")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise SystemExit(
            f"{weights_path} not found. Run run_calibration.py first — "
            f"this script evaluates an existing calibrated_weights.json, "
            f"it does not produce one."
        )

    calc = OPSCalculator(weights_path=str(weights_path), gap_tau_hours=args.gap_tau_hours)

    print(f"\n{'Event':<32} {'Recall':>8}   Affected cells")
    print("-" * 60)
    recalls = []
    for event_id, spread_map, gap_map, roc_map, cells in zip(
            loaded_ids, spread_maps, gap_maps, roc_maps, event_cells_list):
        # strict=False: glacial/infra/nowcast/deformation/imd/cwc terms are
        # not part of historical calibration data (only spread/gap/roc are
        # guaranteed collected) — they correctly contribute 0 here, exactly
        # matching how compute_recall() treats the 4D-only case internally.
        # This is the SAME production compute() every live call site uses,
        # just fed offline historical inputs instead of live pipeline ones.
        ops_map = calc.compute(spread_map, gap_map, roc_map, strict=False)
        r = recall_at_threshold(ops_map, cells, args.threshold_pct)
        recalls.append(r)
        print(f"{event_id:<32} {r:>7.1%}   {len(cells)}")

    valid_recalls = [r for r in recalls if not np.isnan(r)]
    mean_recall = float(np.mean(valid_recalls)) if valid_recalls else float("nan")
    print("-" * 60)
    print(f"{'MEAN HOLDOUT RECALL':<32} {mean_recall:>7.1%}")
    print(f"\nThis is the number safe to give judges — it was never seen by "
          f"calibrate_weights(). The calibration-set recall calibrate_weights() "
          f"printed when you ran run_calibration.py is a fit-quality number, "
          f"not a validation number; don't quote it as one.")


if __name__ == "__main__":
    main()
