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
import hashlib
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
    """Unified diff of every instrumented file against its original (injected.diff).

    The original is the one the plan was made from (`plan.originals`), not
    whatever is in `source_dir` now; both sides are read as UTF-8 and split
    at line feeds only, the way the tool counts lines, so the line numbers in
    the diff are the tool's. `source_dir` is not read.

    The text the frontend pastes into every file unchanged (the recorder,
    some 300 lines) is shown as one line naming its length and hash: it says
    nothing about this run that one line does not, and repeated in every file
    it would bury the lines that do. So this diff is for reading, not for
    applying. The constants of the build stay visible.
    """
    pasted = frontends.get(plan.frontend).pasted_header().rstrip("\n")
    stand_in = ""
    if pasted:
        digest = hashlib.sha256(pasted.encode()).hexdigest()[:16]
        lines = pasted.count("\n") + 1
        stand_in = (
            f"// [the recorder: {lines} lines, sha256 {digest}; "
            "one line in this diff, all in the copy]"
        )
    parts = []
    for name, raw in sorted(plan.originals.items()):
        old = raw.decode("utf-8", errors="replace")
        new = (copy_dir / name).read_bytes().decode("utf-8", errors="replace")
        if pasted:  # pasted with the file's own line ending (`write` keeps it)
            crlf = old.split("\n", 1)[0].endswith("\r")
            new = new.replace(pasted.replace("\n", "\r\n") if crlf else pasted, stand_in, 1)
        parts += _unified(_lines(old), _lines(new), name)
    return "".join(parts)


def _lines(text: str) -> list[str]:
    """Split at line feeds only, keeping them, as `str.splitlines` does not:
    it also splits at form feeds and other separators the tool does not count."""
    rows = text.split("\n")
    return [row + "\n" for row in rows[:-1]] + ([rows[-1]] if rows[-1] else [])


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
