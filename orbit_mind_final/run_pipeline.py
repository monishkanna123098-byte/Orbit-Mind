"""
run_pipeline.py — ORBIT-MIND 2.0 end-to-end orchestrator.

WHY THIS FILE EXISTS: before this, there was no way to actually get output
out of this codebase without either (a) writing one-off scripts, or
(b) running `streamlit run visualize.py` and looking at a browser. Neither
produces a file you can hand to someone or attach to a submission. This
script runs the full chain — data -> ensemble -> nowcast -> InSAR ->
nine-term OPS -> monsoon-aware tasking -> dual output -> TwinState save —
and writes real files to disk:

    output/tasking_list.json   / .txt   — NRSC Emergency Imaging Cell output
    output/ndma_brief.json     / .txt   — NDMA Anticipatory Action Brief
    output/ops_dashboard.png            — static multi-panel heatmap
    output/run_summary.json             — what ran, in what mode, with which
                                           data sources real vs. synthetic
    output/twin_state.json / .npz       — persistent digital twin state
                                           (reloaded on next run; queryable
                                           at any time via TwinState.query())

Usage:
    python run_pipeline.py                          # synthetic, now, 72h
    python run_pipeline.py --hours-ahead 48 --month 7
    python run_pipeline.py --mode real --data-dir ./data --output-dir ./out
    python run_pipeline.py --twin-state-path ./output/twin_state  # persist state
"""

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# See demo_synthetic.py's top-of-file comment for why this exists: this
# codebase prints arrows/math symbols/emoji throughout, which crashes under
# Windows' default cp1252 console codec. Needed here too since run_pipeline.py
# is a standalone entry point (`python run_pipeline.py --mode ...`), not only
# something demo_synthetic.py imports.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from data_pipeline import DataPipeline, LATS, LONS, N_LAT, N_LON, LAND_MASK
from ensemble_state import EnsembleState
from ops_calculator import OPSCalculator
from orbital_mechanics import SatelliteScheduler
from coverage_optimizer import CoverageOptimizer, apply_monsoon_routing
from insar_module import run_demo_insar_pipeline
import anticipatory_action as aa
from scan_sector_optimizer import run_demo_scan_optimization, RapidScanHistory
from nowcast_model import PrecipNowcaster
from twin_state import TwinState
import sector_data_pipeline as sdp   # [ADDED] seasonal outlook, ocean, drought, reservoir tracks
import agri_advisory                  # [ADDED] Output E
import water_resource_brief           # [ADDED] Output F
import data_assimilation as da        # [ADDED 2.2] blend_twin_fields — see module docstring


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, datetime):
        return o.isoformat()
    raise TypeError(f"Object of type {type(o)} is not JSON serializable")


def run(
    mode: str = "synthetic",
    data_dir: str = "./data",
    weights_path: str = "calibrated_weights.json",
    hours_ahead: int = 72,
    start: datetime = None,
    month: int = None,
    output_dir: str = "./output",
    top_n_brief: int = 5,
    twin_state_path: str = None,
) -> dict:
    start = start or datetime.now(timezone.utc).replace(tzinfo=None)
    month = month or start.month
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── TwinState: load existing state or initialise fresh ────────────────────
    # If twin_state_path is given, the twin's knowledge from the previous run
    # is reloaded. This is what makes it a twin rather than a pipeline that
    # starts from zero every time. On first run the state is fresh (no file).
    ts_path = twin_state_path or str(out_dir / "twin_state")
    twin = TwinState.load(ts_path)

    data_sources_used = {}

    print(f"[1/8] Loading data (mode={mode})...")
    # NOTE: run_pipeline.py's public --mode vocabulary is
    # synthetic/real/validation, but DataPipeline.run() (data_pipeline.py)
    # was written with its own vocabulary: synthetic/live/validation. This
    # mismatch meant `run_pipeline.py --mode real` raised
    # ValueError("Unknown mode: real") before ever reaching step [1/8] —
    # found by actually running --mode real end-to-end while wiring the
    # GraphCast/Open-Meteo change, not something the AST-based checks catch
    # since both names are valid Python identifiers. Translate here rather
    # than renaming one of the two established vocabularies everywhere.
    data_pipeline_mode = "live" if mode == "real" else mode
    pipeline = DataPipeline(data_dir=data_dir, mode=data_pipeline_mode)
    state = pipeline.run(start=start, hours_ahead=hours_ahead)
    data_sources_used["weather_ensemble"] = state["mode"]

    print("[2/8] Computing ensemble spread / rate of change...")
    ens = EnsembleState(state)
    spread = ens.compute_blended_spread()
    roc = ens.rate_of_change()

    # nowcast_model.py wraps GraphCast inference. mode="real" fetches actual
    # GraphCast output via Open-Meteo's free API (see data_pipeline.py::
    # fetch_graphcast_openmeteo); mode="demo" generates a synthetic field
    # seeded from ensemble spread and month. nowcast_uncertainty feeds w9 in
    # the OPS formula: high where GraphCast and NEPS-G disagree — the twin
    # flags those cells as highest-priority.
    nowcaster_mode = "real" if mode == "real" else "demo"
    print(f"[3/8] Running AI precipitation nowcaster (GraphCast — {nowcaster_mode} mode)...")
    nowcaster = PrecipNowcaster(mode=nowcaster_mode, data_dir=data_dir)
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # suppress demo-mode UserWarning in clean output
            nowcast_precip, nowcast_uncertainty = nowcaster.forecast(
                month=month,
                ensemble_spread=spread,
                ensemble_mean_precip=state.get("ensemble_mean_precip"),
            )
    except RuntimeError as e:
        # Real-mode live fetch failed (network/API issue, not "unimplemented").
        # Fall back explicitly and record that this run did NOT use real
        # GraphCast data, rather than silently downgrading and staying quiet
        # about it in run_summary.json.
        print(f"WARNING: {e}\n         Falling back to demo mode for this run.")
        nowcaster = PrecipNowcaster(mode="demo")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nowcast_precip, nowcast_uncertainty = nowcaster.forecast(
                month=month,
                ensemble_spread=spread,
                ensemble_mean_precip=state.get("ensemble_mean_precip"),
            )
    data_sources_used["nowcaster"] = nowcaster.summary()
    if nowcaster_mode == "real" and nowcaster.mode == "demo":
        data_sources_used["nowcaster"]["real_mode_requested_but_fell_back"] = True

    print("[3b/8] Computing temperature field (t2m) [ADDED]...")
    from data_pipeline import synthetic_t2m_field
    t2m = synthetic_t2m_field(month=month)

    print("[4/8] Running InSAR deformation module (Improvement 1)...")
    insar_out = run_demo_insar_pipeline()
    data_sources_used["insar_deformation"] = (
        "SYNTHETIC -- no real NISAR L-band SLC pairs / SNAPHU-ISCE2 unwrapping "
        "available in this environment. See insar_module.py module docstring."
    )

    print("[5/8] Computing nine-term OPS (w1–w9 + two amplifiers)...")
    calc = OPSCalculator(weights_path=weights_path)
    ops, attribution = calc.compute(
        spread, state["obs_gap"], roc,
        imd_map=state["imd_warning_weight"],
        cwc_map=state["cwc_risk_weight"],
        gsi_amplifier=state["gsi_susceptibility_weight"],
        deformation_flag=insar_out["deformation_flag"],
        glacial_map=state.get("glacial_lake_weight"),
        infra_map=state.get("infrastructure_risk_weight"),
        nowcast_uncertainty=nowcast_uncertainty,    # w9: GraphCast vs NEPS-G disagreement
        return_attribution=True,
        strict=True,   # [ADDED] this call site was already complete — strict=True
                        # makes that a guarantee, not a coincidence, going forward
    )
    data_source_status = state.get("data_source_status", {})
    data_sources_used["imd_warnings"]      = data_source_status.get("imd_warnings", "unknown")
    data_sources_used["cwc_stations"]      = data_source_status.get("cwc_stations", "unknown")
    data_sources_used["gsi_susceptibility"]= data_source_status.get("gsi_susceptibility", "unknown")
    data_sources_used["cloud_probability"] = data_source_status.get("cloud_probability", "synthetic_proxy")
    if Path(weights_path).exists():
        data_sources_used["weights"] = (
            "calibrated (w1-w6 fit against 12 historical events; "
            "w7/w8 literature-default; w9 provisional — see ops_calculator.py)"
        )
    else:
        data_sources_used["weights"] = (
            "DEFAULT for all 9 terms (uncalibrated, see ops_calculator.py)"
        )

    print("[6/8] Computing satellite tasking (NISAR added, monsoon SAR-routing)...")
    sched = SatelliteScheduler()
    tracks = sched._synthetic_tracks(start, hours_ahead) if mode == "synthetic" else sched.compute_tracks(hours_ahead)
    passes = sched.get_india_passes(tracks)
    cloud_mask = apply_monsoon_routing(state["cloud_probability"], month=month)
    optimizer = CoverageOptimizer(ops, passes, cloud_cover_map=cloud_mask)
    tasking_list = optimizer.solve_greedy()
    data_sources_used["monsoon_routing_active"] = month in (6, 7, 8, 9)

    print("[7/8] Running GEO rapid-scan sector optimizer (PRIMARY output)...")
    geo_result = run_demo_scan_optimization(ops, timestamp=start, ops_attribution=attribution)
    data_sources_used["geo_scan_solver"]     = geo_result.get("solver_used", "milp")
    data_sources_used["geo_scan_candidates"] = geo_result["n_candidates"]

    print("[7b/8] Loading sector tracks (seasonal outlook, ocean, drought, reservoir) [ADDED]...")
    # Independent of OPS/tasking above by design -- see sector_data_pipeline.py's
    # module docstring for why these do NOT feed OPSCalculator (timescale
    # mismatch: drought/ocean/seasonal signals move over weeks, OPS is tuned
    # for minutes-to-hours rapid-scan tasking decisions).
    sector = sdp.load_sector_tracks(data_dir=data_dir, month=month, as_of=start)
    data_sources_used.update({f"sector_{k}": v for k, v in sector["data_source_status"].items()})

    print("[8/8] Generating outputs + updating TwinState...")
    brief = aa.generate_brief(ops, attribution, tasking_list, top_n=top_n_brief, timestamp=start)
    agri_brief = agri_advisory.generate_advisory(              # [ADDED] Output E
        sector["drought_index"], sector["seasonal_outlook"],
        top_n=top_n_brief, timestamp=start,
    )
    water_brief = water_resource_brief.generate_brief(          # [ADDED] Output F
        sector["reservoirs_raw"], month=month, timestamp=start,
    )

    # --- Write GEO rapid-scan output (PRIMARY) ---
    with open(out_dir / "geo_scan_sectors.json", "w", encoding="utf-8") as f:
        json.dump(geo_result["json_output"], f, indent=2, default=_json_default)
    (out_dir / "geo_scan_request.txt").write_text(geo_result["human_request"], encoding="utf-8")

    # --- Write LEO tasking list (SECONDARY) ---
    with open(out_dir / "tasking_list.json", "w", encoding="utf-8") as f:
        json.dump(tasking_list, f, indent=2, default=_json_default)
    buf = io.StringIO()
    with redirect_stdout(buf):
        optimizer.print_tasking_list(tasking_list, top_n=max(10, len(tasking_list)))
    (out_dir / "tasking_list.txt").write_text(buf.getvalue(), encoding="utf-8")

    # --- Write NDMA brief ---
    with open(out_dir / "ndma_brief.json", "w", encoding="utf-8") as f:
        json.dump(brief, f, indent=2, default=_json_default)
    buf = io.StringIO()
    with redirect_stdout(buf):
        aa.print_brief(brief)
    (out_dir / "ndma_brief.txt").write_text(buf.getvalue(), encoding="utf-8")

    # --- Write Agricultural Advisory Brief (Output E) [ADDED] ---
    with open(out_dir / "agri_advisory.json", "w", encoding="utf-8") as f:
        json.dump(agri_brief, f, indent=2, default=_json_default)
    buf = io.StringIO()
    with redirect_stdout(buf):
        agri_advisory.print_advisory(agri_brief)
    (out_dir / "agri_advisory.txt").write_text(buf.getvalue(), encoding="utf-8")

    # --- Write Water Resource Bulletin (Output F) [ADDED] ---
    with open(out_dir / "water_resource_brief.json", "w", encoding="utf-8") as f:
        json.dump(water_brief, f, indent=2, default=_json_default)
    buf = io.StringIO()
    with redirect_stdout(buf):
        water_resource_brief.print_brief(water_brief)
    (out_dir / "water_resource_brief.txt").write_text(buf.getvalue(), encoding="utf-8")

    # --- Static dashboard PNG ---
    _render_static_dashboard(
        state, ops, insar_out, nowcast_precip,
        out_dir / "ops_dashboard.png", start, month,
    )

    # --- Update TwinState with this run's complete knowledge ─────────────────
    # [FIXED 2.2] This comment used to say the twin "accumulates knowledge
    # across runs" — that was aspirational, not true: TwinState.load()
    # read the prior state into `twin` and then nothing about it was ever
    # read again before every field got overwritten by .update() below.
    # Found during independent review, not caught at the time this was
    # first written. It's now actually true for the two fields where
    # persistence is physically correct (drought_index, sst_anomaly) —
    # see data_assimilation.py's module docstring for exactly what kind
    # of "data assimilation" this is and, just as importantly, what it
    # explicitly is not (no spatial error covariance — not OI, not
    # 4D-Var, not an EnKF). Every other field is still a plain overwrite,
    # deliberately: see data_assimilation.py for why that's correct for
    # fast, event-driven fields like ops_map and nowcast_precip.
    blended_fields = da.blend_twin_fields(twin, {
        "drought_index": sector["drought_index"],
        "sst_anomaly": sector["sst_anomaly"],
    })

    twin.update(
        ops_map=ops,
        ensemble_spread=spread,
        obs_gap=state["obs_gap"],
        nowcast_precip=nowcast_precip,
        nowcast_uncertainty=nowcast_uncertainty,
        gsi_amplifier=state["gsi_susceptibility_weight"],
        imd_map=state["imd_warning_weight"],
        cwc_map=state["cwc_risk_weight"],
        glacial_map=state.get("glacial_lake_weight"),
        infra_map=state.get("infrastructure_risk_weight"),
        t2m=t2m,       # [ADDED] closes the "extensible to temperature" gap
        roc_map=roc,   # [ADDED] fixes a what-if-simulator consistency bug
        deformation_flag=insar_out["deformation_flag"],  # [ADDED]
        drought_index=blended_fields["drought_index"],      # [CHANGED 2.2] sequentially blended with prior state, not raw overwrite
        sst_anomaly=blended_fields["sst_anomaly"],            # [CHANGED 2.2] sequentially blended with prior state, not raw overwrite
        ocean_wind_stress=sector["ocean_wind_stress"],     # [ADDED 2.1]
        reservoir_margin=sector["reservoir_margin"],       # [ADDED 2.1]
        seasonal_outlook=sector["seasonal_outlook"],       # [ADDED 2.1]
        nowcaster_mode=nowcaster.mode,
        data_sources=data_sources_used,
    )
    twin.save(ts_path)
    twin_query = twin.query()

    # --- Run summary ---
    summary = {
        "run_timestamp_utc": start.isoformat(),
        "mode": mode,
        "hours_ahead": hours_ahead,
        "month_used_for_monsoon_routing": month,
        "n_passes_considered": len(passes),
        "n_passes_tasked": len(tasking_list),
        "n_ndma_zones": len(brief["zones"]),
        "n_agri_advisory_zones": len(agri_brief["zones"]),          # [ADDED]
        "n_water_resource_flags": len(water_brief["flagged"]),       # [ADDED]
        "weights_used": calc.weights,
        "data_sources": data_sources_used,
        "nowcaster": nowcaster.summary(),
        "twin_state": twin_query,
        "outputs": [
            "geo_scan_sectors.json", "geo_scan_request.txt",  # PRIMARY GEO output
            "tasking_list.json", "tasking_list.txt",           # SECONDARY LEO output
            "ndma_brief.json", "ndma_brief.txt",
            "agri_advisory.json", "agri_advisory.txt",          # Output E [ADDED]
            "water_resource_brief.json", "water_resource_brief.txt",  # Output F [ADDED]
            "ops_dashboard.png",
            "twin_state.json", "twin_state.npz",               # persistent state
        ],
        "geo_scan_summary": {
            "n_sectors_recommended": len(geo_result["selected_sectors"]),
            "sectors": [
                {
                    "rank": s["rank"],
                    "lat_c": s["lat_c"],
                    "lon_c": s["lon_c"],
                    "urgency": s["urgency"],
                    "mean_ops": s["mean_ops"],
                }
                for s in geo_result["selected_sectors"]
            ],
        },
    }
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_json_default)

    print(f"\nDone. Outputs written to {out_dir.resolve()}/")
    print(f"Twin state: run #{twin.run_count} | "
          f"{twin_query['cells_critical']} critical cells | "
          f"nowcaster={twin.nowcaster_mode}")
    return summary


def _render_static_dashboard(state, ops, insar_out, nowcast_precip, path, start, month):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extent = [LONS.min(), LONS.max(), LATS.min(), LATS.max()]
    glacial_data = state.get("glacial_lake_weight", np.zeros((N_LAT, N_LON)))
    infra_data   = state.get("infrastructure_risk_weight", np.zeros((N_LAT, N_LON)))
    nowcast_data = nowcast_precip if nowcast_precip is not None else np.zeros((N_LAT, N_LON))

    panels = [
        ("OPS (9-term, amplified + floors)", ops, "inferno"),
        ("AI Nowcast: 6h precip (mm) [w9 source]", nowcast_data, "Blues"),
        ("IMD warning weight (w5)", state["imd_warning_weight"], "YlOrRd"),
        ("CWC risk weight (w6)", state["cwc_risk_weight"], "PuBu"),
        ("Glacial lake proximity (w7)", glacial_data, "cool"),
        ("Infra / dam risk (w8)", infra_data, "Purples"),
        ("GSI susceptibility amplifier", state["gsi_susceptibility_weight"], "Oranges"),
        ("InSAR deformation flag", insar_out["deformation_flag"], "Reds"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(24, 11))
    for ax, (title, data, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(np.where(LAND_MASK, data, np.nan), extent=extent,
                        origin="lower", cmap=cmap, aspect="auto")
        ax.set_title(title, fontsize=11)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        f"ORBIT-MIND 2.0 Digital Twin — {start.strftime('%Y-%m-%d %H:%M UTC')} "
        f"(month={month}, monsoon_routing={'ON' if month in (6,7,8,9) else 'off'})",
        fontsize=14,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run the ORBIT-MIND 2.0 pipeline end-to-end.")
    parser.add_argument("--mode", default="synthetic", choices=["synthetic", "real", "validation"])
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--weights-path", default="calibrated_weights.json")
    parser.add_argument("--hours-ahead", type=int, default=72)
    parser.add_argument("--month", type=int, default=None, help="Override month for monsoon-routing test (1-12)")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--top-n-brief", type=int, default=5)
    parser.add_argument(
        "--twin-state-path", default=None,
        help="Path stem for twin state files (no extension). "
             "Default: <output-dir>/twin_state. "
             "The twin reloads state from <path>.json+.npz on each run, "
             "accumulating knowledge across pipeline executions.",
    )
    args = parser.parse_args()

    summary = run(
        mode=args.mode, data_dir=args.data_dir, weights_path=args.weights_path,
        hours_ahead=args.hours_ahead, month=args.month, output_dir=args.output_dir,
        top_n_brief=args.top_n_brief, twin_state_path=args.twin_state_path,
    )
    print(json.dumps(summary, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
