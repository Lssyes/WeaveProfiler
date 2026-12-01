"""Capability: turn probe.json into an instrumented copy (Spec 4.1 item 1).

Responsible for: asking `frontends.for_sources` which frontend reads the
declared sources, getting the injection plan from it, having it write the
instrumented files into a copy, and producing the diff a human can read.
Not responsible for: understanding any language (frontends); what a probe
does when it runs (recorders); the user's source directory, which is only
ever read.

The same input always gives the same instrumented text.
"""

import difflib
from pathlib import Path

from weaveprof import frontends
from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, RecorderConstants


def plan(probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
    """Check every location of probe.json against the source and place the probes.

    Raises Rejected when a location is not legal (UI 2.4); each problem
    names the nearest legal location.
    """
    return frontends.for_sources(probe.sources).plan(probe, source_dir)


def write(plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
    """Write the instrumented files into `copy_dir`, replacing earlier ones.

    Called once for the counting build and again, with the measured
    constants, for the final build (UI 1.5). Each call starts from the
    original text, so the second replaces the first.
    """
    frontends.get(plan.frontend).write(plan, copy_dir, constants)


def diff(source_dir: Path, copy_dir: Path, plan: InjectionPlan) -> str:
    """Unified diff of every instrumented file against its original (injected.diff)."""
    parts = []
    for name in sorted(plan.originals):
        old = (source_dir / name).read_text(errors="replace").splitlines(keepends=True)
        new = (copy_dir / name).read_text(errors="replace").splitlines(keepends=True)
        parts += _unified(old, new, name)
    return "".join(parts)


def _unified(old: list[str], new: list[str], name: str) -> list[str]:
    """difflib.unified_diff without its junk heuristic, which in a file over
    200 lines takes a line as common as `}` for junk and so shows an
    inserted line as a removed and an added one."""
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    out = [f"--- a/{name}\n", f"+++ b/{name}\n"]
    for group in matcher.get_grouped_opcodes(3):
        first, last = group[0], group[-1]
        out.append(f"@@ -{_span(first[1], last[2])} +{_span(first[3], last[4])} @@\n")
        for tag, a1, a2, b1, b2 in group:
            if tag == "equal":
                out += [" " + row for row in old[a1:a2]]
            else:
                out += ["-" + row for row in old[a1:a2]] + ["+" + row for row in new[b1:b2]]
    return [row if row.endswith("\n") else row + "\n" for row in out]


def _span(start: int, stop: int) -> str:
    """A range as unified diffs write it: first line and count, counted from 1."""
    count = stop - start
    first = start + 1 if count else start
    return str(first) if count == 1 else f"{first},{count}"
