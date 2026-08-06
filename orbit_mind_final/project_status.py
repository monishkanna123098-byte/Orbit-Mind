"""
project_status.py — single source of truth for "is X actually calibrated /
implemented / real right now," derived from on-disk artifacts and static
code inspection rather than from hand-maintained prose.

WHY THIS FILE EXISTS
--------------------
An external audit of this codebase found that "w1 through w6 are calibrated
against 12 documented historical events" was asserted, present tense, as
accomplished fact in three separate places: README.md's fix-table, README.md
Known Weaknesses, and JUDGE_QA.md (the last one scripted as something to say
*out loud* to judges). Meanwhile every actual execution of the pipeline
printed "WARNING: No calibrated weights file found... Using default
weights," and calibrate_weights()'s own docstring said the required
historical archive had not been collected.

Three hand-written claims, one ground truth, nothing checking that they
agreed. That is the exact same bug shape as Bugs 4-6 documented in
README.md section 6 and guarded against by OPSCalculator.compute(strict=
True) + demo_synthetic.py's AST-based static check — a fact computed once,
then independently and silently re-asserted at multiple call sites, with
no mechanism catching drift between them. The difference here is the "call
sites" are prose in two Markdown files instead of kwargs in three Python
files. Same disease, needs the same cure: stop re-asserting the fact by
hand, derive it from the one place it can't lie.

This module is that guardrail, one level up. It does not contain a single
claim about the project. Every field on ProjectStatus is computed by
reading a file or parsing source code. If a claim in README.md or
JUDGE_QA.md doesn't match what this module reports, the claim is wrong —
not this module.

demo_synthetic.py::test_docs_match_ground_truth() (the next fix in this
series) scans README.md/JUDGE_QA.md for a small set of claim-patterns and
checks them against get_status() output, so a stale doc claim fails the
test suite the same way a stale function signature already does elsewhere
in this codebase.

DELIBERATE SCOPE LIMIT: this module only imports the standard library. It
does not import numpy, data_pipeline, or anything else in this package.
That's so it can be run as a cheap, side-effect-free check (e.g. from a
pre-commit hook or before a demo) without triggering the print-heavy
side effects of importing data_pipeline.py (which loads/warns about the
land mask, IMD, CWC, GSI fallbacks the moment it's imported) or requiring
the full scientific stack to be installed. Where this trades off precision
for that independence, the trade-off is documented inline at the field
in question.

USAGE
-----
    from project_status import get_status
    status = get_status()
    print(status.calibration_w1_w6)                  # CalibrationState
    print(status.calibration_w1_w6.justifies_unhedged_claim)  # bool
    print(status.render())                           # human-readable report
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

# See demo_synthetic.py's top-of-file comment for the full explanation.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Number of events the calibration methodology is documented (in
# ops_calculator.py::calibrate_weights's docstring) as requiring for an
# unhedged "calibrated against documented events" claim. Duplicated here
# as a constant, not imported from ops_calculator, to preserve the
# stdlib-only import guarantee above. If the documented event count ever
# changes, update it in both places — the mismatch would be caught by
# demo_synthetic.py::test_calibration_event_count_constants_agree (see
# that test for the cross-check).
REQUIRED_CALIBRATION_EVENTS = 12

_HERE = Path(__file__).resolve().parent


class CalibrationState(str, Enum):
    """
    Ground-truth calibration status for a set of OPS weights, derived from
    on-disk artifacts. Ordered roughly weakest -> strongest evidence.
    """

    NOT_RUN = "not_run"
    # No calibrated_weights.json on disk at all. calibrate_weights() has
    # never been run (or its output was never saved / was deleted).

    UNVERIFIED = "unverified"
    # calibrated_weights.json exists, but its provenance sidecar
    # (calibrated_weights.provenance.json) is missing or unreadable.
    # This is what you'd see for a weights file written by a version of
    # calibrate_weights() that predates the provenance mechanism, or one
    # edited/placed by hand. Treat identically to NOT_RUN for the purpose
    # of "can we claim this was calibrated against real events" — the
    # absence of a provenance record is not evidence of anything.

    SYNTHETIC_ONLY = "synthetic_only"
    # Sidecar exists and explicitly declares data_provenance =
    # "synthetic_smoke_test". The grid-search mechanism ran and the code
    # path is exercised; the numbers mean nothing about real-world skill.

    UNSPECIFIED = "unspecified"
    # Sidecar exists but data_provenance was left at calibrate_weights()'s
    # default ("unspecified") — i.e. nobody declared what the input data
    # actually was. Must not be presented as either "real" or "synthetic";
    # the honest statement is "we don't know, because the caller didn't say."

    REAL_PARTIAL = "real_partial"
    # Sidecar declares data_provenance="real_partial_archive": caller
    # asserts real historical data, but n_events (recorded in the same
    # sidecar) is below REQUIRED_CALIBRATION_EVENTS.

    REAL_FULL = "real_full"
    # Sidecar declares data_provenance="real_full_2018_2023_archive" AND
    # n_events >= REQUIRED_CALIBRATION_EVENTS. This is the only state that
    # justifies an unhedged "calibrated against documented events" claim.

    @property
    def justifies_unhedged_claim(self) -> bool:
        """
        True only when README/JUDGE_QA.md may say, without any hedge,
        "these weights are calibrated against documented real events."
        Every other state requires an explicit caveat in any doc that
        mentions calibration status.
        """
        return self is CalibrationState.REAL_FULL

    @property
    def honest_one_liner(self) -> str:
        """A single sentence that is always true for this state — the
        exact sentence a doc should use in place of a hand-written claim."""
        return {
            CalibrationState.NOT_RUN: (
                "not calibrated — no calibrated weights file exists; the "
                "pipeline runs on reasoned defaults"
            ),
            CalibrationState.UNVERIFIED: (
                "a weights file exists but its provenance can't be verified "
                "(no provenance sidecar) — treat as uncalibrated until re-run"
            ),
            CalibrationState.SYNTHETIC_ONLY: (
                "the calibration mechanism has been run and verified against "
                "synthetic test data only — not against real historical events"
            ),
            CalibrationState.UNSPECIFIED: (
                "a weights file exists but the run that produced it never "
                "declared whether its input was real or synthetic data"
            ),
            CalibrationState.REAL_PARTIAL: (
                f"calibrated against real historical data, but fewer than "
                f"{REQUIRED_CALIBRATION_EVENTS} events — treat as preliminary"
            ),
            CalibrationState.REAL_FULL: (
                f"calibrated against the full real {REQUIRED_CALIBRATION_EVENTS}"
                f"-event historical archive"
            ),
        }[self]


@dataclass(frozen=True)
class ProjectStatus:
    calibration_w1_w6: CalibrationState
    calibration_n_events: Optional[int]          # None if NOT_RUN/UNVERIFIED
    calibration_recall: Optional[float]          # None if NOT_RUN/UNVERIFIED

    # w7 (glacial), w8 (infra), w9 (nowcast disagreement) are never fit by
    # calibrate_weights() — they're always literature/provisional defaults
    # (see ops_calculator.py::calibrate_weights, which explicitly backfills
    # these three from DEFAULT_WEIGHTS regardless of calibration status).
    # This is a static fact about the current methodology, not something
    # that needs runtime detection — hardcoding it here is the accurate
    # statement, not a shortcut. If a future revision adds real calibration
    # for w7/w8/w9, whoever does that work should update this fact (and
    # the demo_synthetic.py test that pins it — see
    # test_w7_w8_w9_never_calibrated_assumption_still_holds) at the same time.
    w7_w8_w9_calibrated: bool = False

    nowcaster_real_mode_implemented: bool = False
    nowcaster_real_mode_detection_method: str = ""

    land_mask_package_available: bool = False

    insar_real_mode_exists: bool = False

    # [ADDED] Sector-track ground truth — see the "_SECTOR_TRACK_WRITER_FILES"
    # section above for why this exists and how each field is computed.
    sector_seasonal_outlook_cached: bool = False
    sector_ocean_state_cached: bool = False
    sector_reservoir_storage_cached: bool = False
    sector_ocean_state_consumed: bool = False
    sector_ocean_state_consumed_by: tuple = ()
    sector_da_blending_active: bool = False
    agri_advisory_nadams_disclaimer_present: bool = False

    def render(self) -> str:
        """Human-readable report. Safe to print or quote — every line is
        derived, not asserted."""
        lines = [
            "ORBIT-MIND project status (derived from disk state, not prose):",
            f"  w1-w6 calibration : {self.calibration_w1_w6.value}"
            f" — {self.calibration_w1_w6.honest_one_liner}",
        ]
        if self.calibration_n_events is not None:
            lines.append(
                f"                       ({self.calibration_n_events} events, "
                f"recall={self.calibration_recall})"
            )
        lines += [
            f"  w7/w8/w9 calibration: {'yes' if self.w7_w8_w9_calibrated else 'no'}"
            f" — always literature/provisional defaults by design",
            f"  GraphCast real mode : "
            f"{'implemented' if self.nowcaster_real_mode_implemented else 'NOT implemented'}"
            f" (detected via: {self.nowcaster_real_mode_detection_method})",
            f"  Land mask accuracy  : "
            f"{'real coastline (global-land-mask installed)' if self.land_mask_package_available else 'rectangular approximation (package not installed)'}",
            f"  InSAR real mode     : "
            f"{'exists' if self.insar_real_mode_exists else 'does not exist — synthetic only, unconditionally'}",
            f"  Sector caches       : seasonal_outlook={'yes' if self.sector_seasonal_outlook_cached else 'no'}, "
            f"ocean_state={'yes' if self.sector_ocean_state_cached else 'no'}, "
            f"reservoir_storage={'yes' if self.sector_reservoir_storage_cached else 'no'} "
            f"(no -> synthetic_fallback at runtime)",
            f"  Ocean state used    : "
            f"{'yes, by ' + ', '.join(self.sector_ocean_state_consumed_by) if self.sector_ocean_state_consumed else 'NO — fetched and persisted, but nothing reads sst_anomaly/ocean_wind_stress back out'}",
            f"  DA blending active  : "
            f"{'yes — run_pipeline.py calls data_assimilation.blend_twin_fields()' if self.sector_da_blending_active else 'NO — TwinState.update() is a pure overwrite, no fusion with prior state'}",
            f"  Agri NADAMS caveat  : "
            f"{'present' if self.agri_advisory_nadams_disclaimer_present else 'MISSING — agri_advisory.py no longer discloses this is not NADAMS'}",
        ]
        return "\n".join(lines)


def _read_calibration_state(
    weights_path: str = "calibrated_weights.json",
) -> tuple[CalibrationState, Optional[int], Optional[float]]:
    weights_file = Path(weights_path)
    if not weights_file.exists():
        return CalibrationState.NOT_RUN, None, None

    provenance_path = weights_file.with_suffix("").with_suffix(".provenance.json")
    if not provenance_path.exists():
        return CalibrationState.UNVERIFIED, None, None

    try:
        with open(provenance_path) as f:
            prov = json.load(f)
        declared = prov["data_provenance"]
        n_events = int(prov["n_events"])
        recall = float(prov["recall_achieved"])
    except (json.JSONDecodeError, KeyError, ValueError, OSError):
        # Sidecar exists but is malformed/unreadable — same treatment as
        # missing: we cannot verify the claim, so we do not grant it.
        return CalibrationState.UNVERIFIED, None, None

    if declared == "synthetic_smoke_test":
        return CalibrationState.SYNTHETIC_ONLY, n_events, recall
    if declared == "unspecified":
        return CalibrationState.UNSPECIFIED, n_events, recall
    if declared == "real_partial_archive":
        return CalibrationState.REAL_PARTIAL, n_events, recall
    if declared == "real_full_2018_2023_archive":
        if n_events >= REQUIRED_CALIBRATION_EVENTS:
            return CalibrationState.REAL_FULL, n_events, recall
        # Caller claimed the full-archive provenance label but the event
        # count on record doesn't back it up — this is exactly the
        # "label says more than the data supports" failure mode this
        # whole mechanism exists to catch. Downgrade, don't trust the label.
        return CalibrationState.REAL_PARTIAL, n_events, recall

    # Unrecognized provenance string. calibrate_weights() itself validates
    # against _VALID_PROVENANCE and raises before writing, so this branch
    # should be unreachable for files this codebase produced — but if the
    # sidecar was hand-edited or came from a future version with new
    # enum values this module doesn't know about yet, fail toward the
    # cautious state rather than guessing.
    return CalibrationState.UNVERIFIED, n_events, recall


def _detect_nowcaster_real_mode() -> tuple[bool, str]:
    """
    Static-inspect nowcast_model.py's PrecipNowcaster._forecast_real() for
    an unconditional `raise NotImplementedError`. Mirrors the AST-based
    static-check pattern already used by
    demo_synthetic.py::test_production_call_sites_use_strict_mode, applied
    here to a different question: not "did every call site pass the right
    kwarg" but "does this method actually do the thing its docstring and
    the README claim it does."

    Conservative by construction: presence of ANY NotImplementedError raise
    anywhere in the method body is treated as "not implemented," even if
    it's inside a conditional branch. That may occasionally under-credit a
    partially-implemented method, which is the safe direction to err in —
    the failure mode this whole file exists to prevent is OVER-crediting.
    """
    source_path = _HERE / "nowcast_model.py"
    if not source_path.exists():
        return False, "nowcast_model.py not found"

    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    target_method = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "PrecipNowcaster":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_forecast_real":
                    target_method = item
                    break

    if target_method is None:
        return False, (
            "PrecipNowcaster._forecast_real() not found by AST parse — "
            "treating as not implemented (fail toward the cautious state)"
        )

    for node in ast.walk(target_method):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_name = None
            if isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                exc_name = node.exc.func.id
            elif isinstance(node.exc, ast.Name):
                exc_name = node.exc.id
            if exc_name == "NotImplementedError":
                return False, (
                    "AST scan of PrecipNowcaster._forecast_real() found an "
                    "unconditional `raise NotImplementedError`"
                )

    return True, (
        "AST scan of PrecipNowcaster._forecast_real() found no "
        "`raise NotImplementedError` — appears implemented; verify with a "
        "real run before relying on this, this check only rules out the "
        "known-unimplemented state, it doesn't prove correctness"
    )


def _detect_insar_real_mode() -> bool:
    """
    insar_module.py currently has exactly one pipeline entry point,
    run_demo_insar_pipeline(), and no real-mode counterpart — unlike
    nowcast_model.py, there's no mode="real"/mode="demo" branch to
    inspect, because the real-mode branch doesn't exist yet at all.

    Detection: look for any top-level function whose name suggests a
    real-mode pipeline (contains "real" or is named run_insar_pipeline
    without the "_demo_" infix). If one appears in a future revision,
    this returns True and render() stops asserting "synthetic only,
    unconditionally" — forcing whoever reads status output to notice
    and go verify, rather than this module silently continuing to claim
    synthetic-only after someone actually built the real path.
    """
    source_path = _HERE / "insar_module.py"
    if not source_path.exists():
        return False

    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            name = node.name.lower()
            if "real" in name or name == "run_insar_pipeline":
                return True
    return False


# ---------------------------------------------------------------------------
# [ADDED] Sector-track ground truth (seasonal outlook, ocean state, drought,
# reservoir storage — sector_data_pipeline.py / agri_advisory.py /
# water_resource_brief.py).
#
# WHY THIS SECTION EXISTS: an external audit of the ORBIT-MIND 2.1 sector-
# track additions found the same disease this whole module was built to
# cure, just in the newest 20% of the codebase — project_status.py and
# doc_consistency_check.py had zero references to any of the three new
# modules, so their "OK" meant nothing about claims made regarding them.
# SUBMISSION.md's sector-track rows were hand-verified prose, not
# get_status()-derived rows, which is exactly the pre-machinery failure
# mode the rest of this file exists to eliminate. This section closes
# that gap the same way every other field here is computed: from disk
# state or source code, not from someone's memory of what they built.
# ---------------------------------------------------------------------------

# Files that legitimately DEFINE, FETCH, or PERSIST the sector-track ocean
# fields — excluded from the "is this consumed anywhere" scan below, since
# scanning them would trivially always find the field name (that's where
# it's produced) and the check could never report False.
_SECTOR_TRACK_WRITER_FILES = {
    "sector_data_pipeline.py",
    "twin_state.py",
    "run_pipeline.py",
    "demo_synthetic.py",
    "project_status.py",
}


def _identifier_referenced_outside(identifier: str, exclude_files: set) -> tuple[bool, list]:
    """
    True if `identifier` appears as an actual Name, Attribute, or string-
    constant AST reference (not prose in a docstring/comment) in any .py
    file in this directory other than those in exclude_files.

    This exists specifically to catch the failure mode found during
    independent review of the sector tracks: sst_anomaly and
    ocean_wind_stress were fetched and written into TwinState but read by
    nothing — "captures ocean state" was true only in the narrowest
    sense. That was found by a one-time manual grep. This function
    encodes the same check as a permanent, automated one: if a real
    consumer is added later and then silently removed again, get_status()
    flips back to False and any doc still claiming otherwise starts
    failing doc_consistency_check.py, instead of needing a second manual
    audit to notice.

    AST-based, not a raw text search, so a docstring mentioning the field
    name in prose (this codebase's docstrings do that constantly) doesn't
    produce a false "consumed" positive.
    """
    hits = []
    for path in sorted(_HERE.glob("*.py")):
        if path.name in exclude_files:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == identifier:
                hits.append(path.name)
                break
            if isinstance(node, ast.Attribute) and node.attr == identifier:
                hits.append(path.name)
                break
            if isinstance(node, ast.Constant) and node.value == identifier:
                hits.append(path.name)
                break
    return (len(hits) > 0), hits


def _detect_sector_ocean_state_consumed() -> tuple[bool, tuple]:
    """
    Whether ocean-state data (sst_anomaly / ocean_wind_stress) actually
    influences a computed output — not just whether the field name
    appears somewhere.

    Two independent ways this can be true, both checked:
    (a) A file OUTSIDE the writer set references the field by name (a
        genuinely separate consumer module, e.g. visualize.py's Panel
        -0.9 displaying it). The original design of this function.
    (b) sector_data_pipeline.py's own load_sector_tracks() calls
        compute_drought_index() with a non-None sst_anomaly= keyword
        argument. This is the actual computational fix built for Fix 3:
        the real consumer (ocean_sst_drought_modifier(), called from
        compute_drought_index()) is a sibling function in the SAME
        module as the fetcher, which is a legitimate architecture, not
        evidence the field is unused. Checking only (a) would mean this
        detector could report True purely because a dashboard panel
        happens to display the raw number, while staying blind to
        whether the number actually drives any computation — and would
        flip back to False if that dashboard panel were ever removed,
        even though the computational consumption is still fully intact.
        Found and fixed during Fix 3's own development, not by a second
        external review — see the engineering log.
    """
    sst_found, sst_files = _identifier_referenced_outside("sst_anomaly", _SECTOR_TRACK_WRITER_FILES)
    wind_found, wind_files = _identifier_referenced_outside("ocean_wind_stress", _SECTOR_TRACK_WRITER_FILES)
    consumed_by = list(sorted(set(sst_files) | set(wind_files)))

    computational_wiring = _detect_ocean_computational_wiring()
    if computational_wiring:
        consumed_by.append("sector_data_pipeline.py::compute_drought_index (same-module wiring)")

    return (sst_found or wind_found or computational_wiring), tuple(sorted(set(consumed_by)))


def _detect_ocean_computational_wiring() -> bool:
    """
    AST-checks that load_sector_tracks() in sector_data_pipeline.py
    actually calls compute_drought_index(...) with a keyword argument
    named sst_anomaly whose value is not a literal None — i.e. the
    pipe is actually connected, not just that both functions happen to
    accept/produce a field with that name. Mirrors the "import AND call,
    not just import" discipline used by _detect_da_blending_active()
    below.
    """
    source_path = _HERE / "sector_data_pipeline.py"
    if not source_path.exists():
        return False
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    target_func = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "load_sector_tracks":
            target_func = node
            break
    if target_func is None:
        return False

    for node in ast.walk(target_func):
        if isinstance(node, ast.Call):
            func = node.func
            is_compute_drought_call = (
                (isinstance(func, ast.Name) and func.id == "compute_drought_index")
                or (isinstance(func, ast.Attribute) and func.attr == "compute_drought_index")
            )
            if not is_compute_drought_call:
                continue
            for kw in node.keywords:
                if kw.arg == "sst_anomaly":
                    is_literal_none = isinstance(kw.value, ast.Constant) and kw.value.value is None
                    if not is_literal_none:
                        return True
    return False


def _detect_sector_cache_files() -> tuple[bool, bool, bool]:
    """Whether the three real-data cache files sector_data_pipeline.py
    checks for actually exist on disk right now — mirrors the reasoning
    behind checking calibrated_weights.json's existence for w1-w6, applied
    to the three new fetch-or-synthetic-fallback streams that use a cache
    file instead of a live API (see sector_data_pipeline.py's module
    docstring for why: none of IMD LRF, INCOIS-GODAS/OSCAT-3, or the CWC
    reservoir bulletin have a documented public JSON API)."""
    data_dir = _HERE / "data"
    return (
        (data_dir / "imd_lrf_latest.json").exists(),
        (data_dir / "ocean_state_latest.json").exists(),
        (data_dir / "cwc_reservoir_storage_latest.json").exists(),
    )


def _detect_da_blending_active() -> bool:
    """
    Whether run_pipeline.py actually calls data_assimilation.py's
    blend_twin_fields() before twin.update() overwrites the prior state —
    not just whether the module exists or is imported. An import with no
    call would be the same "present but not consumed" failure mode this
    whole section exists to catch, just one level removed (a module
    that's wired in name only). Both an import of data_assimilation AND
    a call to blend_twin_fields() are required for this to return True.
    """
    source_path = _HERE / "run_pipeline.py"
    if not source_path.exists():
        return False
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    imports_da = any(
        (isinstance(node, ast.ImportFrom) and node.module == "data_assimilation")
        or (isinstance(node, ast.Import) and any(a.name == "data_assimilation" for a in node.names))
        for node in ast.walk(tree)
    )
    if not imports_da:
        return False

    calls_blend = any(
        isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == "blend_twin_fields")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "blend_twin_fields")
        )
        for node in ast.walk(tree)
    )
    return calls_blend


def _detect_agri_advisory_nadams_disclaimer() -> bool:
    """Cheap regression guard that agri_advisory.py's explicit "this is
    not NADAMS" disclaimer wasn't silently deleted in a later edit —
    string presence, not semantic verification, but that's enough to
    catch the disclaimer vanishing entirely, which is the failure mode
    that actually matters here."""
    source_path = _HERE / "agri_advisory.py"
    if not source_path.exists():
        return False
    return "NADAMS" in source_path.read_text(encoding="utf-8")


def get_status(weights_path: str = "calibrated_weights.json") -> ProjectStatus:
    """Compute current ProjectStatus by reading disk state and source code.
    No caching — this is meant to always reflect the current working tree,
    not a snapshot from process start."""
    calib_state, n_events, recall = _read_calibration_state(weights_path)
    nowcaster_real, nowcaster_method = _detect_nowcaster_real_mode()
    land_mask_available = importlib.util.find_spec("global_land_mask") is not None
    insar_real = _detect_insar_real_mode()

    seasonal_cached, ocean_cached, reservoir_cached = _detect_sector_cache_files()
    ocean_consumed, ocean_consumed_by = _detect_sector_ocean_state_consumed()
    da_active = _detect_da_blending_active()
    nadams_disclaimer = _detect_agri_advisory_nadams_disclaimer()

    return ProjectStatus(
        calibration_w1_w6=calib_state,
        calibration_n_events=n_events,
        calibration_recall=recall,
        w7_w8_w9_calibrated=False,
        nowcaster_real_mode_implemented=nowcaster_real,
        nowcaster_real_mode_detection_method=nowcaster_method,
        land_mask_package_available=land_mask_available,
        insar_real_mode_exists=insar_real,
        sector_seasonal_outlook_cached=seasonal_cached,
        sector_ocean_state_cached=ocean_cached,
        sector_reservoir_storage_cached=reservoir_cached,
        sector_ocean_state_consumed=ocean_consumed,
        sector_ocean_state_consumed_by=ocean_consumed_by,
        sector_da_blending_active=da_active,
        agri_advisory_nadams_disclaimer_present=nadams_disclaimer,
    )


if __name__ == "__main__":
    print(get_status().render())
