"""What a frontend is: one way of writing kernels (Spec 9).

Responsible for: the interface every frontend implements, and naming the
data it exchanges with the rest of the engine.
Not responsible for: any particular language (one module per frontend), or
what a record looks like (recorders).
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from weaveprof.formats.probe import ProbeSpec


class SiteKind(str, Enum):
    REGION_BEGIN = "region_begin"
    REGION_END = "region_end"
    ISSUE = "issue"
    WAIT_BEGIN = "wait_begin"
    WAIT_END = "wait_end"


@dataclass(frozen=True)
class Mark:
    """What a record from a probe site means for one declaration of probe.json."""

    kind: SiteKind
    ref: str  # JSON pointer into probe.json, e.g. "/regions/3" or "/async/0/wait/1"
    text: str  # the source line the declaration points at, echoed in the summary


@dataclass(frozen=True)
class ProbeSite:
    """One place where the instrumented copy writes a record."""

    id: int  # goes into the record's tag; counted from 1
    file: str
    line: int
    before: bool  # inserted before `line`, otherwise after it
    # Usually one. Several when declarations share a place: two async
    # operations waited for on one line, or a wait that is also a region.
    # They share the probe and its record (UI 2.5).
    # "After line 9" and "before line 10" are two sites in the same gap; in
    # the instrumented text the first comes first.
    marks: tuple[Mark, ...]
    slot: str | None  # source expression recorded with it, for async operations
    loops: tuple[tuple[int, int], ...]  # line ranges of the enclosing loops, innermost first


@dataclass(frozen=True)
class ScopeSite:
    """A function that needs the recorder's scope object (UI 2.4).

    `function` is a name only, and overloads share it: the function is the one
    in `file` whose definition spans `lines`.
    """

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
    """Everything needed to write the instrumented copy. Same input, same plan.

    How to write it:
    - Start from the file as it is, never from what the parser was shown
      (`tree.Source.raw`, not `data`).
    - Several things can go in front of the same line, and after it. In front:
      the scope object, then the probes, then the save of a wrapped call.
      After: the restore of a wrapped call, then the probes. "After line 9"
      comes before "in front of line 10".
    - The recorder's text goes at the top of every instrumented file, below
      `#pragma once` or the opening of an include guard if there is one. Two
      instrumented files may be included in one compilation unit: the text
      guards itself against a second inclusion, and its `#define`s are the
      same in every file.
    """

    frontend: str
    sites: tuple[ProbeSite, ...]
    scopes: tuple[ScopeSite, ...]
    # Every file something goes into, as it was planned against (`raw`): the
    # copy is always written from these, however often it is written.
    originals: dict[str, bytes]


@dataclass(frozen=True)
class RecorderConstants:
    """Compile-time constants written into the instrumented copy (UI 1.5).

    Switching from the counting build to the final build is writing the copy
    again with different constants and rebuilding.
    """

    counting: bool  # true: probes only count, nothing is recorded
    n_segments: int  # segments the host maps, one per warp; an upper bound in the counting build
    launch: int  # which launch of the kernel records, counted from 0
    segment_log2: int  # a segment holds 2 ** segment_log2 records; not used by the counting build
    warps_per_cta: int  # not used by the counting build, which reads it off the block size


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

    def pasted_header(self) -> str:
        """Text `write` pastes unchanged into every instrumented file, whatever
        the constants; injected.diff shows it as one line. Empty if none."""

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Environment the instrumented run needs.

        Extension hook (Spec 9): a frontend whose probes are inserted while
        the program runs passes what it needs through here.
        """

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        """Files produced by the build or the run that contain the kernel."""
