"""
xref_check.py — verifies every "§N" / "§Na" section cross-reference in
README.md, JUDGE_QA.md, and schedule_30h.md actually resolves to a real
heading, instead of trusting that it does.

WHY THIS FILE EXISTS
--------------------
An external audit found README.md's own fix-table and Known Weaknesses
section citing "§5" and "§5b" for a validation-narrative discussion — but
README.md's top-level headers jump directly from "## 4." to "## 6.":
there is no "## 5." at all. schedule_30h.md's pre-hackathon checklist
independently cites the same missing section ("§5 in README") for a task
("write the honest validation narrative") that was apparently meant to
live in a section that was never given a number.

Building this checker (rather than just eyeballing the doc) turned up
more broken citations than the initial read found: "§2c", "§4b", and "§4d"
also don't resolve. Those three are a different failure mode from the
missing §5 — README.md's header structure actually uses TWO unrelated
lettering conventions:
  - "### 3a." / "### 3b." — real number+letter headings, nested under and
    numbered to match top-level section 3.
  - "### Layer 2b" / "### Layer 2c" / "### Layer 4b" — an internal "Layer"
    counter that is NOT nested under top-level sections 2/4 at all (every
    "Layer" heading sits inside section 4), and whose numbers coincidentally
    collide with unrelated top-level section numbers.
"§2c" and "§4b" as bare citations were informal shorthand for "Layer 2c" /
"Layer 4b" with the word "Layer" silently dropped — legible to whoever
already knew the document, not resolvable by a first-time reader or this
checker. The fix (applied alongside adding this file) was to rewrite those
citations to name the Layer explicitly rather than teach this checker to
treat "§2c" and "Layer 2c" as equivalent — doing that would just enshrine
the exact collision-prone shorthand that caused the confusion.

SCOPE
-----
Two citation grammars, checked against README.md's actual headings:
  1. Bare "§N" (no letter) — must match a "## N." heading.
  2. Bare "§Na" (one lowercase letter) — must match a "### Na." heading
     EXACTLY. (Deliberately does NOT also accept "### Layer Na" as a match
     — see rationale above.)

Cross-file citations, checked against the same README.md headings:
  - "README §N[a]" or "§N[a] in README" (found in schedule_30h.md,
    JUDGE_QA.md, and SUBMISSION.md — the short judge-facing summary added
    alongside this file, which references README.md's numbered sections
    for detail rather than duplicating them).

Also checked: "demo_synthetic.py §N" (bare number only — that file's
sections aren't lettered), against demo_synthetic.py's own numbered
`print("\\n[N] ...")` section markers.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Set, Tuple

# See demo_synthetic.py's top-of-file comment for the full explanation.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

_HERE = Path(__file__).resolve().parent

_CITATION = re.compile(r"§(\d+)([a-z]?)")
_CROSS_FILE_README = re.compile(
    r"README §(\d+)([a-z]?)|§(\d+)([a-z]?) in README"
)
_DEMO_SYNTHETIC_CITATION = re.compile(r"demo_synthetic\.py`?\s*§(\d+)")


def _readme_headers(readme_text: str) -> Tuple[Set[str], Set[str]]:
    """
    Return (valid bare '## N.' numbers, valid '### Na.' labels).

    A '### Na.' label only counts as valid if 'N' also has a real '## N.'
    parent heading. Without this check, a regression that removes or
    renumbers a top-level heading while leaving its lettered children
    untouched (plausible: someone reorganizes top-level sections and
    forgets the subsections reference the old number) would go
    undetected — the orphaned '### Na.' text is still a literal string
    match for '§Na' even with no parent section left to nest it under.
    Found by deliberately simulating exactly that regression to check
    this function actually catches it, not by inspection: the first
    version of this function didn't, and passed anyway until tested.
    """
    h2 = set(re.findall(r"^## (\d+)\.", readme_text, re.MULTILINE))
    h3_all = set(re.findall(r"^### (\d+[a-z])\.", readme_text, re.MULTILINE))
    h3 = {label for label in h3_all if re.match(r"\d+", label).group() in h2}
    return h2, h3


def _demo_synthetic_sections(text: str) -> Set[str]:
    return set(re.findall(r'print\("\\n\[(\d+)\]', text))


def _context(text: str, pos: int) -> str:
    return text[max(0, pos - 50): pos + 25].replace("\n", " ").strip()


@dataclass(frozen=True)
class XrefViolation:
    source: str
    citation: str
    context: str

    def __str__(self) -> str:
        return f"[{self.source}] {self.citation!r} does not resolve to any real heading — near: {self.context!r}"


def check_xrefs() -> List[XrefViolation]:
    violations: List[XrefViolation] = []

    readme_path = _HERE / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    h2, h3 = _readme_headers(readme_text)

    demo_path = _HERE / "demo_synthetic.py"
    demo_sections = (
        _demo_synthetic_sections(demo_path.read_text(encoding="utf-8"))
        if demo_path.exists() else set()
    )

    def valid_readme_citation(num: str, letter: str) -> bool:
        return (f"{num}{letter}" in h3) if letter else (num in h2)

    # --- README.md's own same-file citations ---
    # Exclude spans already claimed by a "demo_synthetic.py §N" citation --
    # that §N targets a different document's numbering, checked separately.
    demo_spans = [m.span() for m in _DEMO_SYNTHETIC_CITATION.finditer(readme_text)]
    for m in _CITATION.finditer(readme_text):
        if any(s <= m.start() < e for s, e in demo_spans):
            continue
        num, letter = m.group(1), m.group(2)
        if not valid_readme_citation(num, letter):
            violations.append(XrefViolation(
                source="README.md",
                citation=f"§{num}{letter}",
                context=_context(readme_text, m.start()),
            ))

    for m in _DEMO_SYNTHETIC_CITATION.finditer(readme_text):
        if m.group(1) not in demo_sections:
            violations.append(XrefViolation(
                source="README.md",
                citation=f"demo_synthetic.py §{m.group(1)}",
                context=_context(readme_text, m.start()),
            ))

    # --- Cross-file citations from other judge-facing docs ---
    for fname in ["schedule_30h.md", "JUDGE_QA.md", "SUBMISSION.md"]:
        path = _HERE / fname
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")

        for m in _CROSS_FILE_README.finditer(text):
            if m.group(1) is not None:
                num, letter = m.group(1), m.group(2)
            else:
                num, letter = m.group(3), m.group(4)
            if not valid_readme_citation(num, letter):
                violations.append(XrefViolation(
                    source=fname,
                    citation=m.group(0),
                    context=_context(text, m.start()),
                ))

        for m in _DEMO_SYNTHETIC_CITATION.finditer(text):
            if m.group(1) not in demo_sections:
                violations.append(XrefViolation(
                    source=fname,
                    citation=m.group(0),
                    context=_context(text, m.start()),
                ))

    return violations


if __name__ == "__main__":
    found = check_xrefs()
    if not found:
        print("OK: every section cross-reference resolves to a real heading.")
    else:
        print(f"FOUND {len(found)} broken cross-reference(s):\n")
        for v in found:
            print(v)
