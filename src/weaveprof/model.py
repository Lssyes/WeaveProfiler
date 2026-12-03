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
    unread: tuple[str, ...] = ()  # files the search for values could not read (not searched)


@dataclass(frozen=True)
class HardwareData:
    """GPU-wide hardware curves sampled during the captured range (Spec 4.1 item 4; PR 14).

    The values are already converted as the device description says (percent of what
    this device can do); the collector's raw counters stay in the raw collection,
    which is deleted.
    """

    source: str  # what sampled them: the collector, the metric set, the frequency
    frequency_hz: int
    # Per device, by the collector's (physical) index: one row per sample: `time` (ns,
    # the collector's clock, the one the kernel launches are on) and one column per
    # curve of the device description, in percent; NaN where the collection lacked it.
    samples: dict[int, Any]
    uuids: dict[int, str]  # physical index -> the device's UUID, to match a process's device
    missing: tuple[str, ...]  # curves of the description that the collection did not have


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
    # The hardware curves, when they were asked for and collected; None otherwise (the
    # figure and the summary say "not collected" by this field's name: review 21).
    hardware: HardwareData | None = None


@dataclass(frozen=True)
class Timeline:
    """Decoded records of the profiled launch on one GPU.

    Times are nanoseconds from the earliest entry anchor on this GPU: each
    warp's cycle counter is mapped to the global timer by its two anchors.
    Arrays are numpy structured arrays, one row per warp or per execution.
    """

    warps_per_cta: int
    # One row per warp that opened: segment, cta, warp, sm, start, end (ns),
    # closed (it wrote its exit anchor), lost (records that did not fit),
    # records (its probes' records), launches (of the kernel it saw), and the
    # header's flags unwrapped and stale (UI appendix 29, 30),
    # start_cycles (its entry cycle count), rate (ns per cycle) and rate_from
    # (where the rate came from: RATE_OWN, RATE_SM_FIT, RATE_OTHERS, RATE_NONE below).
    warps: Any
    # Per declaration of probe.json, by its pointer ("/regions/3",
    # "/async/0/wait/1"): one row per execution: segment, start, end (ns),
    # parent (row in `nested` of the region it is directly inside, -1 if none).
    spans: dict[str, Any]
    # The same executions of every region, in one table, for nesting:
    # ref (index into `refs`), segment, start, end, parent.
    nested: Any
    refs: tuple[str, ...]
    # Per async operation ("/async/0"): its issues: segment, time (ns), slot.
    issues: dict[str, Any]
    unpaired: dict[str, int]  # per declaration: begins or ends that did not pair up
    out_of_order: int  # records whose time is before the one before them in the same warp
    unknown_tags: int  # probe records whose id is not in the plan (a damaged or wrong build)
    # Per async operation ("/async/0"): waits with no issue to pair with.
    waits_without_issue: dict[str, int]
    # The tags of the first record that is earlier than the one before it, and of that one.
    first_out_of_order: tuple[int, int] | None
    # Per async operation: issues on a slot of a CTA that follow another issue on that
    # slot with no wait on it ending in between. Meaningful only when `slot` is declared.
    back_to_back_issues: dict[str, int]
    # The recorded launch's grid and block size, as the recorder wrote them (zeros if it
    # did not), and how many segments the build mapped: compared with the constants.
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    n_segments: int
    # Bytes of shared memory the recorded launch added per CTA (dynamic), as the recorder
    # read it on the device; None if no warp opened (the grid is zeros).
    dynamic_shared: int | None


# Where a warp's rate (ns per cycle, `Timeline.warps["rate_from"]`) came from: its own
# two anchors, a fit over the warps on its SM, the median of other warps, or nowhere.
# From RATE_OTHERS on, the warp's times are not measured: readers count those as unsure.
RATE_OWN, RATE_SM_FIT, RATE_OTHERS, RATE_NONE = 0, 1, 2, 3


@dataclass(frozen=True)
class Instance:
    """One compiled kernel function in one built file (Spec 4.4 structure and
    occupancy; UI 2.4 item 9). A template kernel has one per set of arguments."""

    file: Path
    name: str  # the full name the compiled file and the collector's trace use
    arch: str | None  # the architecture this code is for; None if the file does not say
    registers: int  # per thread
    shared: int  # static shared memory per CTA, in bytes; what the launch adds is not in it
    instructions: dict[str, int]  # how many of each instruction, by mnemonic without modifiers
    probes: frozenset[int]  # the tags its probes store (empty in a build without probes)
