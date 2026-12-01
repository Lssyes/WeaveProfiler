"""probe.json: which kernel to profile and where to put probes (UI 2).

Responsible for: the shape of probe.json; the rules that can be checked from
the file alone; comparing the declared source hashes with the files on disk
(Spec 5.2). Everything wrong with the file is reported in one round.
Not responsible for: whether a line range is a whole statement, or anything
else that needs the source text (inject and the frontend do that); repairing
anything.

There are no warp numbers in this file. Which warps execute a region is a
fact the engine measures (UI 2.2).
"""

import hashlib
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from pydantic import Field, StringConstraints, field_validator

from weaveprof.formats._base import Strict
from weaveprof.formats.feedback import Problem, Rejected, pointer, read_json, validate
from weaveprof.formats.vocab import Action, Check

FILE_NAME = "probe.json"

_SHA256 = r"^sha256:[0-9a-f]{64}$"
Sha256 = Annotated[str, StringConstraints(pattern=_SHA256)]
Name = Annotated[str, StringConstraints(min_length=1)]


class FileLine(Strict):
    """A point in the source: the statement that starts on `line` of `file`."""

    file: Name
    line: int = Field(ge=1)


# Extension hook (Spec 9): today a location is always file + line. When a
# frontend needs another kind, for example an instruction in compiled output,
# this becomes a tagged union with FileLine as its first member.
Location = FileLine


class Region(Strict):
    """A pair of points on one warp: where a stretch of work begins and ends.

    Like brackets, the pairs match and may nest. What is measured is how long
    each execution takes; it is drawn on the warp's own track.

    The file gives the pair as a first and a last line, not as two free
    points. That is a restriction: the two points must be the head and the
    tail of a run of whole statements in one braced block. It is what lets
    the engine tell from the source, before anything runs, that every begin
    has an end and that the end belongs to this very execution.

    The price: a stretch that begins in one branch, or one function, and
    ends in another cannot be written as a region. This is not supported.
    """

    name: Name
    file: Name
    lines: tuple[int, int]  # first and last line, both included
    role: Name | None = None  # a label for the group of warps that run it
    waiting: bool = False  # true when the region does nothing but wait

    @field_validator("lines")
    @classmethod
    def _first_not_after_last(cls, lines: tuple[int, int]) -> tuple[int, int]:
        if not 1 <= lines[0] <= lines[1]:
            raise ValueError("lines must be [first, last] with 1 <= first <= last")
        return lines


class AsyncOp(Strict):
    """An operation issued at one point and waited for at others.

    These are not brackets. The wait may happen on another warp than the
    issue, and several operations may be issued before the first is waited
    for. A wait is paired with its issue by order, or by slot when one is
    given. What is measured is how many are in flight and how long each wait
    takes; it is drawn on a track of its own.
    """

    name: Name
    issue: Location
    wait: tuple[Location, ...] = Field(min_length=1)
    # A source expression valid at the issue point and at every wait point;
    # it pairs a wait with the issue that used the same slot.
    slot: str | None = None


class ProbeSpec(Strict):
    """The whole of probe.json."""

    # Function name of the kernel, without template arguments or namespace.
    kernel: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_]\w*$")]
    # Where recording opens, when it is not the launched function itself: a
    # class's operator() run by a generic kernel (CUTLASS 3), say. Any line
    # of that function's definition. The function must run once per launch
    # on every thread, as the body of a kernel does.
    entry: FileLine | None = None
    # Which launch to profile, counted from 0, when `call` launches the
    # kernel more than once (Spec 8 item 5).
    launch: int | None = Field(default=None, ge=0)
    # Every file the line numbers refer to, relative to the source directory,
    # with its hash at the time the line numbers were read.
    sources: dict[str, Sha256] = Field(min_length=1)
    regions: tuple[Region, ...] = ()
    async_ops: tuple[AsyncOp, ...] = Field(default=(), alias="async")

    @field_validator("sources")
    @classmethod
    def _paths_stay_inside(cls, sources: dict[str, str]) -> dict[str, str]:
        for name in sources:
            if not _is_plain_path(name):
                raise ValueError(f"{name!r} must be a plain path relative to the source directory")
        return sources


def load(input_dir: Path, source_dir: Path) -> ProbeSpec:
    """Read `<input_dir>/probe.json` and check it; raise Rejected listing every problem.

    One round reports the fields that are wrong, the rules that involve
    several fields, and the sources whose hash no longer matches the file in
    `source_dir`. The rules are checked on whatever part of the file can be
    read, so a wrong field does not hide a broken rule elsewhere. Only a
    file that is not JSON at all stops at that one problem.
    """
    document = read_json(input_dir / FILE_NAME)
    spec, problems = validate(ProbeSpec, document, FILE_NAME)
    stale: list[Problem] = []
    if isinstance(document, dict):
        problems += _rule_problems(document)
        stale = _source_problems(document.get("sources"), source_dir)
    if problems or stale:
        advice = [f"Fix {FILE_NAME} and call again."] if problems else []
        # The two copies of the source differing is usually a version mismatch
        # between machines, so no repair is suggested (UI 4.3).
        advice += [
            f"Do not edit the hashes in {FILE_NAME} or the source: find out why the source "
            "here is not the copy the line numbers were read from."
        ] * bool(stale)
        raise Rejected(problems + stale, next=" ".join(advice))
    return spec


def _is_plain_path(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts and name == str(path)


def _entries(value: Any) -> list[tuple[int, dict]]:
    """The entries of a list that are objects, with their positions. What the
    agent wrote may be anything; a part that cannot be read is left out here
    and reported by the format check."""
    if not isinstance(value, list):
        return []
    return [(i, item) for i, item in enumerate(value) if isinstance(item, dict)]


def _rule_problems(document: dict) -> list[Problem]:
    """The rules that involve more than one field, on what can be read of the file."""
    regions, ops = _entries(document.get("regions")), _entries(document.get("async"))
    problems = []
    if document.get("regions") in (None, []) and document.get("async") in (None, []):
        what = "nothing to probe: no regions and no async operations"
        problems.append(_problem(what, (), action=Action.FIX_INPUT))
    problems += _duplicate_problems(regions, ops)
    sources = document.get("sources")
    if not isinstance(sources, dict):
        return problems
    used = [(("regions", i, "file"), region.get("file")) for i, region in regions]
    if isinstance(document.get("entry"), dict):
        used.append((("entry", "file"), document["entry"].get("file")))
    for i, op in ops:
        if isinstance(op.get("issue"), dict):
            used.append((("async", i, "issue", "file"), op["issue"].get("file")))
        waits = _entries(op.get("wait"))
        used += [(("async", i, "wait", j, "file"), wait.get("file")) for j, wait in waits]
    for where, name in used:
        if isinstance(name, str) and name not in sources:
            what = f"{name} is used here but is not listed in sources"
            problems.append(_problem(what, where, action=Action.ADD_SOURCE, to={"file": name}))
    return problems


def _duplicate_problems(
    regions: list[tuple[int, dict]], ops: list[tuple[int, dict]]
) -> list[Problem]:
    """A region is identified by name + role, an async operation by name."""
    problems = []
    seen: set[tuple[Any, Any]] = set()
    for i, region in regions:
        key = (region.get("name"), region.get("role"))
        if isinstance(key[0], str) and key in seen:
            what = f"two regions are both named {key[0]!r} with role {key[1]!r}"
            problems.append(_problem(what, ("regions", i), action=Action.SET_ROLE))
        seen.add(key)
    names: set[Any] = set()
    for i, op in ops:
        name = op.get("name")
        if isinstance(name, str) and name in names:
            what = f"two async operations are both named {name!r}"
            problems.append(_problem(what, ("async", i, "name"), action=Action.FIX_INPUT))
        names.add(name)
    return problems


def _source_problems(sources: Any, source_dir: Path) -> list[Problem]:
    """Compare each declared hash with the file on disk. Facts only."""
    problems = []
    for name, expected in sources.items() if isinstance(sources, dict) else ():
        if not (isinstance(expected, str) and re.match(_SHA256, expected) and _is_plain_path(name)):
            continue
        path = source_dir / name
        if not path.is_file():
            problems.append(_problem(f"source file {name} not found", ("sources", name)))
            continue
        actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            what = f"source file {name} differs from the hash in {FILE_NAME}"
            measured = {"file": name, "expected": expected, "actual": actual}
            problems.append(_problem(what, ("sources", name), measured=measured))
    return problems


def _problem(
    what: str,
    where: tuple[str | int, ...],
    *,
    action: Action = Action.NONE,
    measured: dict | None = None,
    to: dict | None = None,
) -> Problem:
    return Problem(
        check=Check.INPUT,
        what=what,
        measured=measured or {},
        where=f"{FILE_NAME}:{pointer(*where)}",
        action=action,
        to=to,
        who="agent",
    )
