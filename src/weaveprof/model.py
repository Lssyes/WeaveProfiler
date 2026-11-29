"""Plain data passed between capability modules.

Responsible for: the in-memory records that one capability produces and
another consumes. They carry no behaviour, so that capability modules never
need to import each other (Spec 9).
Not responsible for: anything stored in a file (formats), or the injection
plan (frontends, because a frontend produces it).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from weaveprof.formats.feedback import Problem
from weaveprof.frontends.base import RecorderConstants


@dataclass(frozen=True)
class RunPlan:
    """What one run of the program under test does inside the helper library (UI 1.5)."""

    warmup: int  # calls before timing starts
    timed: int  # calls that are timed
    save_calls: tuple[int, ...]  # calls after which the outputs are saved
    capture_call: int | None  # the call bracketed by collector markers, if any
    constants: RecorderConstants | None  # None: this run uses the original build


@dataclass(frozen=True)
class ProcessResult:
    """One process that called the helper library; one GPU per process (Spec 4.1 item 9)."""

    gpu_index: int
    gpu_uuid: str
    call_us: tuple[float, ...]
    outputs: dict[str, dict[int, Path]]  # output name -> call number -> saved file
    records: Path | None  # records of the profiled launch, when the run kept them
    counts: Path | None  # per-warp record counts, from a counting run


@dataclass(frozen=True)
class RunOutcome:
    returncode: int
    timed_out: bool
    processes: tuple[ProcessResult, ...]
    log: Path


@dataclass(frozen=True)
class KernelWindow:
    """One launch of one kernel on the collector's time axis."""

    gpu_index: int
    name: str
    start_ns: int
    end_ns: int


@dataclass(frozen=True)
class HardwareData:
    """Hardware counters of one GPU, already converted to percentages.

    Extension hook (Spec 9): `curves` are sampled over time; `totals` are one
    number per run, for vendors whose counters cannot be sampled.
    """

    kind: Literal["curves", "totals"]
    t_ns: np.ndarray | None  # time axis; None for totals
    series: dict[str, np.ndarray]


@dataclass(frozen=True)
class CaptureData:
    windows: tuple[KernelWindow, ...]  # every launch of every kernel in the collected range
    hardware: dict[int, HardwareData]  # by GPU index; empty when none was collected


@dataclass(frozen=True)
class Timeline:
    """Decoded records of the profiled launch on one GPU, as parallel arrays."""

    gpu_index: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    warps_per_cta: int
    # One entry per warp that started.
    warp_cta: np.ndarray
    warp_index: np.ndarray  # index within the CTA
    warp_sm: np.ndarray
    warp_open_ns: np.ndarray
    warp_close_ns: np.ndarray
    warp_lost: np.ndarray  # records dropped because the warp's slot was full
    # One entry per execution of a phase.
    span_site: np.ndarray  # id of the probe site that began it
    span_warp: np.ndarray  # row in the warp arrays
    span_begin_ns: np.ndarray
    span_end_ns: np.ndarray
    # One entry per wait that was paired with an issue.
    async_site: np.ndarray
    async_issue_ns: np.ndarray
    async_wait_begin_ns: np.ndarray
    async_wait_end_ns: np.ndarray
    async_waiter: np.ndarray  # row in the warp arrays
    problems: tuple[Problem, ...]  # unpaired or out-of-order records, missing exit anchors
