"""What a frontend is: one way of writing kernels (Spec 9).

Responsible for: the interface every frontend implements and the data it
exchanges with the rest of the engine: the injection plan and the recorder
constants.
Not responsible for: any particular language (one module per frontend), or
what a record looks like (recorders, formats.records).
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from weaveprof.formats.probe import ProbeSpec


class SiteKind(str, Enum):
    PHASE_BEGIN = "phase_begin"
    PHASE_END = "phase_end"
    ISSUE = "issue"
    WAIT_BEGIN = "wait_begin"
    WAIT_END = "wait_end"


@dataclass(frozen=True)
class Mark:
    """What a record from a probe site means for one declaration of probe.json."""

    kind: SiteKind
    ref: str  # JSON pointer into probe.json, e.g. "/phases/3" or "/async/0/wait/1"
    text: str  # the source line the declaration points at, echoed in the summary


@dataclass(frozen=True)
class ProbeSite:
    """One place where the instrumented copy writes a record."""

    id: int  # goes into the record's tag; counted from 1
    file: str
    line: int
    before: bool  # inserted before `line`, otherwise after it
    # Usually one. Several when declarations share a place: two async
    # operations waited for on one line, or a wait that is also a phase.
    # They share the probe and its record (UI 2.5).
    # "After line 9" and "before line 10" are two sites in the same gap; in
    # the instrumented text the first comes first.
    marks: tuple[Mark, ...]
    slot: str | None  # source expression recorded with it, for async operations
    loops: tuple[tuple[int, int], ...]  # line ranges of the enclosing loops, innermost first


@dataclass(frozen=True)
class ScopeSite:
    """A function that needs the recorder's scope object (UI 2.4)."""

    function: str
    file: str
    line: int  # the object is placed before this line
    is_kernel_entry: bool
    # Statements in this function that call another function with a scope
    # object, as (line to save before, line to restore after).
    call_sites: tuple[tuple[int, int], ...]
    lines: tuple[int, int]  # first and last line of the function: which probes it holds
    called_from: int  # how many of all the call sites above call this function


@dataclass(frozen=True)
class InjectionPlan:
    """Everything needed to write the instrumented copy. Same input, same plan."""

    frontend: str
    sites: tuple[ProbeSite, ...]
    scopes: tuple[ScopeSite, ...]


@dataclass(frozen=True)
class RecorderConstants:
    """Compile-time constants written into the instrumented copy (UI 1.5).

    Switching from the counting build to the final build is writing the copy
    again with different constants and rebuilding.

    Known weak spot: slots of a power-of-two size per warp are how the first
    recorder works, not something every recorder must share. If a second
    recorder sizes its buffer differently, this becomes that recorder's own
    data and the rest of the engine only passes it along.
    """

    counting: bool  # true: probes only count; nothing is recorded
    slot_log2: int  # each warp's slot holds 2 ** slot_log2 records
    n_slots: int
    warps_per_cta: int
    launch: int  # only this launch records, counted from 0


class Frontend(Protocol):
    name: str
    suffixes: tuple[str, ...]  # source file suffixes this frontend reads

    def plan(self, probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
        """Decide where every probe goes. Reads the source, changes nothing.

        Raises Rejected when a location in probe.json is not legal, with the
        nearest legal one in each problem.
        """

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        """Write the instrumented files into the copy (Spec 4.1 item 1)."""

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Environment the instrumented run needs.

        Extension hook (Spec 9): a frontend whose probes are inserted while
        the program runs passes what it needs through here.
        """

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        """Files produced by the build or the run that contain the kernel."""
