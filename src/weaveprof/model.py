"""Plain data passed between capability modules.

Responsible for: naming the in-memory records that one capability produces
and another consumes. They carry no behaviour, so that capability modules
never need to import each other (Spec 9).
Not responsible for: anything stored in a file (formats), or the injection
plan (frontends, because a frontend produces it).

Each record gets its fields from the change that first produces one.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunPlan:
    """What one run of the program under test does inside the helper library (UI 1.5).

    The runner writes it, with where to write, into the file the helper reads.
    """

    calls: int  # how many times `call` is called
    save_outputs: tuple[int, ...] = ()  # after which calls the outputs are saved, counted from 1
    record_call: int | None = None  # after which call the record buffer is saved
    # The collector's markers: before call `first` and after call `last` (counted from 1).
    mark_calls: tuple[int, int] | None = None
    buffer_bytes: int | None = None  # size of the record buffer; None for the original build


@dataclass(frozen=True)
class RunOutcome:
    """What one run of the program under test left behind.

    `processes` holds only the result.json files that were written. The helper
    writes none when it fails before starting (a second wp.run, a bad output
    name, no plan): no process at all is a failed run, and run.log says why.
    """

    exit_code: int | None  # of the whole command, `wrap` included; None if it was killed
    started: bool  # whether the tested program started at all (`wrap` may have stopped first)
    timed_out: bool  # killed for running longer than run.json's timeout_s
    queued_s: float  # from starting the command until the tested program started
    ran_s: float  # from then until it ended
    processes: tuple[dict, ...]  # what each tested process reported (the helper's result.json)
    log: Path  # everything the command wrote, `wrap` included
    leaked: tuple[str, ...]  # names of environment variables whose values turned up in the files


@dataclass(frozen=True)
class CaptureData:
    """Kernel windows and hardware counters collected around one run.

    Kernels are the launches inside the captured range (the call the helper
    marked), from every process of the run, on the collector's one time axis.
    """

    source: str  # what collected them, as the vendor names it
    visible_devices: str | None  # the vendor's visible-devices variable, seen inside the run
    # One row per kernel launch: pid, device (as the process numbered it), start and
    # end (ns on the collector's clock, shared by all processes), name (index into names
    # and mangled).
    kernels: Any
    names: tuple[str, ...]  # demangled, for people
    mangled: tuple[str, ...]  # the same kernels' mangled names: what a compiled file's symbols are


@dataclass(frozen=True)
class Timeline:
    """Decoded records of the profiled launch on one GPU."""
