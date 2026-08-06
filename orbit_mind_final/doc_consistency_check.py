"""
doc_consistency_check.py — verifies that judge-facing prose about
calibration status (and, as of the addition below, sector-track ocean-
data consumption) agrees with project_status.get_status(), instead of
trusting that a hand-written claim was kept in sync with the code by hand.

WHY THIS FILE EXISTS
--------------------
See project_status.py's module docstring for the full incident this is
responding to. In short: "w1 through w6 are calibrated against 12
documented historical events" was asserted, present tense, in three
separate places, while no calibration had actually been run against real
data anywhere. project_status.py fixed the *ground truth* problem (there is
now one place that can answer the question correctly). This file is the
other half: it makes sure the prose actually gets checked against that
ground truth, instead of drifting away from it again the next time
somebody edits README.md at 2am before a deadline.

[ADDED] A second, independent incident extended this file rather than
starting a new one: an external review of the ORBIT-MIND 2.1 sector-track
work found sst_anomaly/ocean_wind_stress were fetched and persisted into
TwinState but consumed by nothing, while project_status.py and this file
had zero awareness the three new modules existed at all — the exact same
disease as the calibration incident, in the codebase's newest 20%. Rather
than write a second, parallel checking mechanism, OCEAN_CONSUMPTION_CLAIM_PATTERN
below reuses the same "short allowlist, cross-checked against get_status()"
design as the original calibration pattern. This file now checks TWO claim
shapes, not one — see each pattern's own comment for its specific incident.

SCOPE, DELIBERATELY
--------------------
This checks README.md, JUDGE_QA.md, schedule_30h.md, SUBMISSION.md (full
text), and ops_calculator.py's MODULE docstring only — not the whole
ops_calculator.py file. SUBMISSION.md was added alongside this note: a
short, judge-facing summary (README.md is the detailed engineering log,
kept as-is) whose claims are checked by this same mechanism rather than
trusted to stay in sync by hand — the exact failure mode this file exists
to prevent, just in a newer document.

The whole-file scan was tried during development and rejected: this
codebase's engineering-log writing style means ops_calculator.py contains
extensive meta-commentary ABOUT the calibration-claim pattern (comments
explaining what project_status.py checks for, docstring notes quoting the
exact phrase this checker looks for) which matches the same claim regex as
an actual claim, with no reliable way to structurally distinguish
"discussing the pattern" from "asserting the pattern" using comment text
alone. Rather than chase that with ever-more-specific exclusion rules
(the same trap that produced the original bug — hand-maintained special
cases silently going stale), the scan is scoped to where it can be precise:

  - README.md / JUDGE_QA.md / schedule_30h.md: these are the actual
    judge-facing artifacts the original audit found the overclaim in, and
    they are prose, not code with legitimate purpose-describing docstrings
    to avoid tripping over.
  - ops_calculator.py's module docstring specifically, extracted via
    ast.get_docstring() — a structurally well-defined region, unlike `#`
    comments (which the stdlib `ast` module doesn't expose at all; getting
    those would need `tokenize`, and would reintroduce the same
    can't-tell-claim-from-commentary noise).

The one real overclaim living in a `#` comment (the DEFAULT_WEIGHTS block
in ops_calculator.py) was corrected by hand in the same change that added
this file, precisely because it sits directly next to the weight values it
describes and is the least likely of any of these locations to silently
drift unnoticed again — unlike a judge-facing Markdown file living 700
lines away from the code it describes, which is exactly the failure mode
this file exists to catch automatically.

USAGE
-----
    from doc_consistency_check import check_docs
    violations = check_docs()
    assert not violations, violations
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import project_status

# See demo_synthetic.py's top-of-file comment for the full explanation.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

_HERE = Path(__file__).resolve().parent

# Matches the SHAPE of an unhedged calibration-completion claim: a
# calibration/fit/validation verb, connected via "against" or "on" to
# "documented" or "real", connected to "event(s)". Deliberately narrow —
# this is a short allowlist of one claim shape, not general-purpose NLP,
# per the audit's original design note ("a short allowlist, not fuzzy
# NLP"). The `|` in the excluded-character classes stops a match from
# spanning across Markdown table cell boundaries.
CLAIM_PATTERN = re.compile(
    r"\b(?:calibrat\w+|fit(?:ted)?|validate\w*)\b[^.!?|]{0,70}\b(?:against|on)\b"
    r"[^.!?|]{0,40}\b(?:document\w+|real)\b[^.!?|]{0,20}\bevents?\b",
    re.IGNORECASE,
)

# Words that, appearing in the SAME clause as a claim match, mean the
# claim is describing a future/conditional state rather than asserting
# a completed one right now.
HEDGE_MARKERS = [
    "will ", "once ", "plan to", "pending", "not yet", "hasn't", "has not",
    "have not", "not calibrated", "todo",
]

# [ADDED] Second claim shape, same narrow-allowlist philosophy: matches a
# claim that ocean-state data (sst_anomaly / ocean_wind_stress) actively
# DRIVES/FEEDS/INFORMS a downstream computation. Added after an external
# review found sst_anomaly and ocean_wind_stress were fetched and
# persisted into TwinState but read by nothing — "closes the oceanic-
# processes gap" was true only in the narrowest sense (data captured, not
# acted on). This pattern exists so that claim shape gets the same
# machine cross-check as the calibration claim shape above, instead of
# only being caught by a one-off manual audit a second time.
OCEAN_CONSUMPTION_CLAIM_PATTERN = re.compile(
    r"\b(?:ocean state|sst_anomaly|ocean_wind_stress|sea.surface.temperature)\b"
    r"[^.!?|]{0,80}\b(?:drives?|feeds?|informs?|consumed by|used by|wired into)\b",
    re.IGNORECASE,
)

OCEAN_HEDGE_MARKERS = [
    "not yet", "not consumed", "captured, not", "fetched and persisted, but",
    "nothing reads", "does not yet drive", "does not yet feed", "todo",
    "do not feed", "does not feed", "don't feed", "doesn't feed",
]

# [ADDED] Third checked-claim shape, different in kind from the other two:
# not a hedge-vs-claim judgment call, just a stale number. The exact
# literal count of tests in demo_synthetic.py has drifted from what the
# docs claimed THREE separate times across two revisions (55 -> 116,
# 131 -> 132 claimed when actual was 131) -- caught only by a manual
# ruthless-audit pass each time, never by any checker, despite this file
# existing specifically to catch drift like this. Ground truth is a
# static count of `run_test(...)` registrations in demo_synthetic.py, not
# a live run -- this check is meant to be cheap enough to run every time.
_TEST_COUNT_LINE_PATTERN = re.compile(r"\b(\d{1,4})\s+tests\b", re.IGNORECASE)
_TEST_COUNT_RATIO_PATTERN = re.compile(r"\b(\d{1,4})\s*/\s*(\d{1,4})\b")


def _actual_test_count(demo_synthetic_path: Path) -> Optional[int]:
    """
    Static count of `run_test(` registrations — cheap, no import/execution.

    BUG FIX: previously anchored on `^run_test\\(` (column 0 only), which
    silently missed any run_test(...) call registered inside an indented
    block — e.g. the streamlit end-to-end test at demo_synthetic.py:1296,
    which is wrapped in `try: ... except ImportError:` so it's skipped
    gracefully when streamlit isn't installed, rather than unconditionally
    registered at module level like every other test. That undercounted
    the real, currently-running suite by exactly 1 (found by actually
    diffing this count against demo_synthetic.py's own printed
    "RESULTS: n/n tests passed" line, not by inspection) — the same
    "ground truth tool has its own blind spot" failure mode this checker
    exists to catch elsewhere, just turned on itself. Fixed by matching
    `run_test(` at any indentation level; still excludes the
    `def run_test(name, fn):` definition line itself, since that starts
    with "def ", not "run_test(", even after leading whitespace is
    stripped.
    """
    if not demo_synthetic_path.exists():
        return None
    text = demo_synthetic_path.read_text(encoding="utf-8")
    return len(re.findall(r"^\s*run_test\(", text, re.MULTILINE))


def _find_stale_test_count_claims(text: str, actual: int) -> List[str]:
    """
    Scan line-by-line (not whole-text) so a numeric claim is only flagged
    when it appears on a line that actually mentions tests — avoids
    matching unrelated N/N ratios elsewhere in a doc.
    """
    stale = []
    for line in text.splitlines():
        if "test" not in line.lower():
            continue
        for m in _TEST_COUNT_LINE_PATTERN.finditer(line):
            if int(m.group(1)) != actual:
                stale.append(line.strip())
        for m in _TEST_COUNT_RATIO_PATTERN.finditer(line):
            a, b = int(m.group(1)), int(m.group(2))
            if a == b and a != actual:  # self-referential ratio, e.g. "133/133"
                stale.append(line.strip())
    return stale


_CLAUSE_BOUNDARY = re.compile(r"[.!?—](?=\s|$)|\|")


def _clause_bounds(text: str, start: int, end: int) -> str:
    """
    Return just the clause containing text[start:end] — bounded by the
    nearest sentence-ending punctuation, Markdown table-cell pipe, or
    blank line in either direction.

    Why not just split the whole document into sentences up front: tried
    that first. This codebase's writing style routinely packs an unhedged
    claim about one weight subset (w1-w6) into the same paragraph, one
    clause away, from a hedge about a DIFFERENT subset (w9's validation,
    "...has not been validated..."). A hedge-word check over a whole
    paragraph or a fixed character window picks up that unrelated hedge
    and wrongly suppresses a real, adjacent, unhedged claim. Bounding to
    the specific clause the match lives in avoids that cross-contamination
    in both directions (also verified: it does NOT under-scope, since
    genuinely hedged claims in this codebase keep their hedge word in the
    same clause/sentence as the claim itself).

    Why a period is only a boundary when followed by whitespace/end-of-
    string, not on sight: a bare `text.find(".")` treats the period in
    `ops_calculator.py` or `calibrated_weights.json` as a sentence end.
    This codebase's prose references filenames constantly, so that
    version truncated clauses mid-sentence whenever a hedge happened to
    come after a file reference in the same sentence — found by testing
    the fix's own corrected prose against this checker before shipping
    it, not by inspection.

    Why an em-dash is ALSO a boundary: found by deliberately simulating a
    future regression (rewriting a fixed sentence back to its original
    overclaim) to check this checker actually still catches it, rather
    than trusting it because it currently passes. "Six of nine weights
    are calibrated against real events — they have ... a clear path to
    real data once we collect the historical archive" has a real,
    unhedged false claim before the dash and a hedge ("once") that
    belongs to a different sub-clause after it. Without treating the dash
    as a boundary, that trailing hedge reached back across the dash and
    suppressed a claim it has nothing to do with — the exact
    cross-contamination this function exists to prevent, just via a
    connector this codebase uses constantly and the boundary set hadn't
    accounted for yet.

    PHRASING CONVENTION THIS IMPLIES for anyone editing these docs later:
    when hedging a calibration claim, put the hedge in the SAME clause as
    the claim, BEFORE any em-dash — e.g. "...is implemented and tested,
    but has not yet been run against real data (see project_status.py) —
    [elaboration]." NOT "...is implemented and tested (§4) — [claim
    continues]... has not yet been run..." with the hedge stranded after
    the dash. This isn't an arbitrary rule for this checker's convenience:
    a reader skimming a dash-joined sentence is also more likely to catch
    the first clause and miss a hedge buried after the dash, so the
    convention makes the prose more honest for a human skimming it, not
    just for this regex.
    """
    left = -1
    for m in _CLAUSE_BOUNDARY.finditer(text, 0, start):
        left = m.end()
    left_blank = text.rfind("\n\n", 0, start)
    if left_blank != -1:
        left = max(left, left_blank + 1)
    left = max(left, 0)

    m = _CLAUSE_BOUNDARY.search(text, end)
    right = m.start() if m else len(text)
    right_blank = text.find("\n\n", end)
    if right_blank != -1:
        right = min(right, right_blank)
    return text[left:right]


def _in_open_checklist_item(text: str, pos: int) -> bool:
    """
    True if `pos` falls inside the continuation of an unchecked Markdown
    checklist item ("- [ ] ..."), i.e. no blank line separates the nearest
    preceding checklist marker from `pos`.

    This exists because of a real case found while building this checker:
    schedule_30h.md's pre-hackathon checklist says (inside a `- [ ]` item)
    "the correct answer is: 'w1-w4 were calibrated against 12 events...'"
    — quoting what to say ONCE that checkbox is done, not asserting it's
    true now. A checked item ("- [x]") is NOT treated as open — if
    someone marks a checklist item done, whatever it describes is being
    asserted as current, and should be checked like any other claim.
    """
    before = text[:pos]
    markers = list(re.finditer(r"^(\s*)([-*])\s*\[([ xX]?)\]", before, re.MULTILINE))
    if not markers:
        return False
    last = markers[-1]
    if last.group(3).strip().lower() == "x":
        return False
    between = text[last.end() : pos]
    return not re.search(r"\n\s*\n", between)


def _find_unhedged_claims(text: str, pattern=CLAIM_PATTERN, hedge_markers=HEDGE_MARKERS) -> List[str]:
    hits = []
    for m in pattern.finditer(text):
        clause = _clause_bounds(text, m.start(), m.end())
        if any(h in clause.lower() for h in hedge_markers):
            continue
        if _in_open_checklist_item(text, m.start()):
            continue
        hits.append(clause.strip())
    return hits


@dataclass(frozen=True)
class Violation:
    source: str
    claim_text: str
    reason: str

    def __str__(self) -> str:
        return f"[{self.source}] {self.claim_text!r}\n    -> {self.reason}"


def check_docs(weights_path: str = "calibrated_weights.json") -> List[Violation]:
    """
    Return every unhedged calibration-completion claim found in the
    judge-facing docs (and ops_calculator.py's module docstring) that is
    NOT currently justified by project_status.get_status(). An empty list
    means every such claim in scope is either properly hedged or backed by
    a real, verified full calibration run.
    """
    status = project_status.get_status(weights_path)
    unhedged_ok = status.calibration_w1_w6.justifies_unhedged_claim
    violations: List[Violation] = []

    actual_test_count = _actual_test_count(_HERE / "demo_synthetic.py")

    prose_sources = ["README.md", "JUDGE_QA.md", "schedule_30h.md", "SUBMISSION.md"]
    for name in prose_sources:
        path = _HERE / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for claim in _find_unhedged_claims(text):
            if not unhedged_ok:
                violations.append(
                    Violation(
                        source=name,
                        claim_text=claim,
                        reason=(
                            f"asserts completed real-event calibration, but "
                            f"project_status reports calibration_w1_w6="
                            f"{status.calibration_w1_w6.value} "
                            f"({status.calibration_w1_w6.honest_one_liner})"
                        ),
                    )
                )
        # [ADDED] Ocean-consumption claim shape — see OCEAN_CONSUMPTION_CLAIM_PATTERN
        # above for why this exists.
        if not status.sector_ocean_state_consumed:
            for claim in _find_unhedged_claims(
                text, pattern=OCEAN_CONSUMPTION_CLAIM_PATTERN, hedge_markers=OCEAN_HEDGE_MARKERS
            ):
                violations.append(
                    Violation(
                        source=name,
                        claim_text=claim,
                        reason=(
                            "asserts ocean state actively drives/feeds a downstream "
                            "computation, but project_status reports "
                            "sector_ocean_state_consumed=False — sst_anomaly/"
                            "ocean_wind_stress are fetched and persisted, not read "
                            "back out by anything"
                        ),
                    )
                )
        # [ADDED] Stale test-count claim shape — see _find_stale_test_count_claims
        # above for why this exists (drifted three times, uncaught, before this).
        if actual_test_count is not None:
            for line in _find_stale_test_count_claims(text, actual_test_count):
                violations.append(
                    Violation(
                        source=name,
                        claim_text=line,
                        reason=(
                            f"cites a test count that does not match the "
                            f"{actual_test_count} run_test(...) registrations "
                            f"currently in demo_synthetic.py — update the number "
                            f"or regenerate this line"
                        ),
                    )
                )

    ops_calc_path = _HERE / "ops_calculator.py"
    if ops_calc_path.exists():
        tree = ast.parse(ops_calc_path.read_text(encoding="utf-8"))
        module_doc = ast.get_docstring(tree) or ""
        for claim in _find_unhedged_claims(module_doc):
            if not unhedged_ok:
                violations.append(
                    Violation(
                        source="ops_calculator.py (module docstring)",
                        claim_text=claim,
                        reason=(
                            f"asserts completed real-event calibration, but "
                            f"project_status reports calibration_w1_w6="
                            f"{status.calibration_w1_w6.value} "
                            f"({status.calibration_w1_w6.honest_one_liner})"
                        ),
                    )
                )

    return violations


if __name__ == "__main__":
    found = check_docs()
    if not found:
        print("OK: no documentation claims outrun project_status ground truth.")
    else:
        print(f"FOUND {len(found)} claim(s) that outrun ground truth:\n")
        for v in found:
            print(v)
            print()
