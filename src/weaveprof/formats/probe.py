"""probe.json: which kernel to profile and where to put probes (UI 2).

Responsible for: the shape of probe.json; the rules that can be checked from
the file alone; comparing the declared source hashes with the files on disk
(Spec 5.2).
Not responsible for: whether a line range is a whole statement, or anything
else that needs the source text (inject and the frontend do that); repairing
anything.

There are no warp numbers in this file. Which warps execute a phase is a
fact the engine measures (UI 2.2).
"""

import hashlib
from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import Field, StringConstraints, field_validator

from weaveprof.formats._base import Strict
from weaveprof.formats.feedback import Problem, Rejected, pointer, read_input
from weaveprof.formats.vocab import Action, Check

FILE_NAME = "probe.json"

Sha256 = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
Name = Annotated[str, StringConstraints(min_length=1)]


class FileLine(Strict):
    """A point in the source: the statement that starts on `line` of `file`."""

    file: Name
    line: int = Field(ge=1)


# Extension hook (Spec 9): today a location is always file + line. When a
# frontend needs another kind, for example an instruction in compiled output,
# this becomes a tagged union with FileLine as its first member.
Location = FileLine


class Phase(Strict):
    """A stretch of code whose every execution is timed."""

    name: Name
    file: Name
    lines: tuple[int, int]  # first and last line, both included
    role: Name | None = None  # a label for the group of warps that run it
    waiting: bool = False  # true when the phase does nothing but wait

    @field_validator("lines")
    @classmethod
    def _first_not_after_last(cls, lines: tuple[int, int]) -> tuple[int, int]:
        if not 1 <= lines[0] <= lines[1]:
            raise ValueError("lines must be [first, last] with 1 <= first <= last")
        return lines


class AsyncOp(Strict):
    """An operation issued at one point and waited for at another."""

    name: Name
    issue: Location
    wait: tuple[Location, ...] = Field(min_length=1)
    # A source expression valid at the issue point and at every wait point;
    # it pairs a wait with the issue that used the same slot. Without it,
    # waits are paired with issues in order.
    slot: str | None = None


class ProbeSpec(Strict):
    """The whole of probe.json."""

    # Function name of the kernel, without template arguments or namespace.
    kernel: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_]\w*$")]
    # Which launch to profile, counted from 0, when `call` launches the
    # kernel more than once (Spec 8 item 5).
    launch: int | None = Field(default=None, ge=0)
    # Every file the line numbers refer to, relative to the source directory,
    # with its hash at the time the line numbers were read.
    sources: dict[str, Sha256] = Field(min_length=1)
    phases: tuple[Phase, ...] = ()
    async_ops: tuple[AsyncOp, ...] = Field(default=(), alias="async")

    @field_validator("sources")
    @classmethod
    def _paths_stay_inside(cls, sources: dict[str, str]) -> dict[str, str]:
        for name in sources:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or name != str(path):
                raise ValueError(f"{name!r} must be a plain path relative to the source directory")
        return sources


def load(input_dir: Path) -> ProbeSpec:
    """Read and validate `<input_dir>/probe.json`; raise Rejected on any violation."""
    spec = read_input(ProbeSpec, input_dir / FILE_NAME)
    problems = _rule_problems(spec)
    if problems:
        raise Rejected(problems, next=f"Fix {FILE_NAME} and call again.")
    return spec


def check_sources(spec: ProbeSpec, source_dir: Path) -> None:
    """Compare each declared hash with the file on disk; raise Rejected if any differs.

    The problems state facts only (Spec 5.2). The two copies of the source
    differing is usually a version mismatch between machines, so no repair
    is suggested and `next` says what not to do (UI 4.3).
    """
    problems = []
    for name, expected in spec.sources.items():
        path = source_dir / name
        if not path.is_file():
            problems.append(_problem(f"source file {name} not found", ("sources", name)))
            continue
        actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            problems.append(
                _problem(
                    f"source file {name} differs from the hash in {FILE_NAME}",
                    ("sources", name),
                    measured={"file": name, "expected": expected, "actual": actual},
                )
            )
    if problems:
        raise Rejected(
            problems,
            next=f"Do not edit the hashes in {FILE_NAME} or the source. Find out why the "
            "source here is not the copy the line numbers were read from.",
        )


def _rule_problems(spec: ProbeSpec) -> list[Problem]:
    """The rules that involve more than one field."""
    problems = []
    if not spec.phases and not spec.async_ops:
        problems.append(
            _problem(
                "nothing to probe: no phases and no async operations",
                (),
                action=Action.FIX_INPUT,
            )
        )
    problems += _duplicate_problems(spec)
    used = [(("phases", i, "file"), phase.file) for i, phase in enumerate(spec.phases)]
    for i, op in enumerate(spec.async_ops):
        used.append((("async", i, "issue", "file"), op.issue.file))
        used += [(("async", i, "wait", j, "file"), w.file) for j, w in enumerate(op.wait)]
    for where, name in used:
        if name not in spec.sources:
            problems.append(
                _problem(
                    f"{name} is used here but is not listed in sources",
                    where,
                    action=Action.ADD_SOURCE,
                    to={"file": name},
                )
            )
    return problems


def _duplicate_problems(spec: ProbeSpec) -> list[Problem]:
    """A phase is identified by name + role, an async operation by name."""
    problems = []
    seen_phases: set[tuple[str, str | None]] = set()
    for i, phase in enumerate(spec.phases):
        if (phase.name, phase.role) in seen_phases:
            problems.append(
                _problem(
                    f"two phases are both named {phase.name!r} with role {phase.role!r}",
                    ("phases", i),
                    action=Action.SET_ROLE,
                )
            )
        seen_phases.add((phase.name, phase.role))
    seen_ops: set[str] = set()
    for i, op in enumerate(spec.async_ops):
        if op.name in seen_ops:
            problems.append(
                _problem(
                    f"two async operations are both named {op.name!r}",
                    ("async", i, "name"),
                    action=Action.FIX_INPUT,
                )
            )
        seen_ops.add(op.name)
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
