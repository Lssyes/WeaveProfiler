"""summary.json: the numbers of one profile call (UI 4.2).

Responsible for: the shape of summary.json. Facts only, no conclusions. The
shape is the same for any number of GPUs: `per_gpu` is a list with one entry
per GPU.
Not responsible for: computing any of the numbers (decode, checks).

summary.json is written only when a call got as far as decoding records. A
call that stops earlier (bad input, a build that fails) leaves feedback.json
only.

Field names are stable so that two summaries can be compared (Spec 4.1 item 8).
"""

from typing import Any, Literal

from pydantic import ConfigDict, Field

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import ExitCode, HardwareMode


class KernelInfo(Strict):
    name: str
    launch: int  # which launch was profiled, counted from 0
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    ctas_started: int  # CTAs that actually ran; never compared with the grid size
    warps_per_cta: int


class EnvInfo(Strict):
    """Facts about the machine and the tools used for this call."""

    model_config = ConfigDict(extra="allow")
    # Every other key is the name of a tool with the version that was used:
    # the engine itself and each external tool it called.
    __pydantic_extra__: dict[str, str]

    device: str
    sm_count: int
    gpus_used: tuple[int, ...]
    others_on_gpu: bool  # another process was on a GPU this call used
    hardware: HardwareMode
    wrap: tuple[str, ...]  # the `wrap` of run.json, as used


class CallTime(Strict):
    orig_median: float
    inst_median: float
    orig_drift_pct: float  # how far the two timed runs of the original differ


class KernelTime(Strict):
    orig: float
    inst: float
    source: str  # where the two durations came from


class Overhead(Strict):
    kernel: float | None  # None when kernel durations could not be measured
    call: float
    basis: Literal["kernel", "call"]  # which of the two the overhead check used


class TimeInfo(Strict):
    """Steady-state durations of the original and the instrumented version (UI 1.7)."""

    runs_each: int
    call_us: CallTime
    kernel_us: KernelTime | None
    overhead_pct: Overhead


class GroupSummary(Strict):
    """Warps, by index within the CTA, that executed the same set of phases."""

    name: str  # from the phases' `role`, or made from the warp range
    warps: str  # e.g. "4-7"
    ctas: int
    covered_pct: float  # share of these warps' time inside any phase
    waiting_pct: float | None  # None for a group that ran no phase


class PhaseSummary(Strict):
    name: str
    role: str | None
    waiting: bool
    warps: str  # measured: which warps executed it
    ctas: int  # measured: on how many CTAs
    call_sites: int  # how many places call the function it lives in
    first_line: str  # source text of the first and last line, echoed so the
    last_line: str  # caller can confirm the range is the one it meant
    count: int
    count_by_warp: dict[str, int]
    total_pct: float  # includes nested phases
    self_pct: float  # excludes nested phases
    mean_us: float
    p50_us: float
    p99_us: float
    flags: tuple[dict[str, Any], ...]  # same undecided shape as Summary.flags


class InFlight(Strict):
    mean: float
    max: int


class ExposedWait(Strict):
    share_of_group_pct: float
    mean_us: float
    p99_us: float


class AsyncConsumer(Strict):
    group: str
    waits: int
    unpaired: int
    in_flight: InFlight
    exposed_wait: ExposedWait


class AsyncSummary(Strict):
    name: str
    issued_by: str  # the group that issues it
    issued: int
    issue_line: str  # echoed source text, as for phases
    wait_lines: tuple[str, ...]
    slot: str | None
    consumers: tuple[AsyncConsumer, ...]


class Spread(Strict):
    min: float
    median: float
    max: float


class Range(Strict):
    min: int
    max: int


class SmSummary(Strict):
    busy_pct: Spread
    ctas_per_sm: Range


class CurveStats(Strict):
    mean: float
    peak: float


class HardwareSummary(Strict):
    """Hardware counters, or the reason there are none. Never synthesised."""

    available: bool
    reason: str | None = None  # why not, when unavailable
    # Extension hook (Spec 9): some vendors give totals per run, not curves.
    kind: Literal["curves", "totals"] = "curves"
    source: str | None = None
    samples_in_window: int | None = None
    alignment_error_pct: float | None = None
    curves: dict[str, CurveStats | None] = {}  # None: this curve does not apply


class ShownInFigure(Strict):
    sm: int
    cta: int


class GpuSummary(Strict):
    gpu: int
    # Start and end of the kernel on this GPU, relative to the earliest start
    # on any GPU: this is what puts several GPUs on one time axis.
    kernel_window_us: tuple[float, float]
    groups: tuple[GroupSummary, ...]
    phases: tuple[PhaseSummary, ...]
    async_ops: tuple[AsyncSummary, ...] = Field(alias="async")
    sm: SmSummary
    hardware: HardwareSummary
    shown_in_figure: ShownInFigure
    time: TimeInfo | None = None  # this GPU's own durations, when several GPUs ran


class OutputCheck(Strict):
    passed: bool = Field(alias="pass")
    mode: Literal["bitwise", "tolerance"]
    orig_repeat_identical: bool  # two consecutive calls in one run agree
    orig_rerun_identical: bool  # two separate runs agree


class RecordsCheck(Strict):
    passed: bool = Field(alias="pass")
    total: int
    unpaired: int
    full_warps: int
    warps_without_exit_anchor: int
    never_executed: tuple[str, ...]  # declared in probe.json, executed 0 times


class OverheadCheck(Strict):
    passed: bool = Field(alias="pass")
    limit_pct: float


class OrigInst(Strict):
    orig: int
    inst: int


class StructureCheck(Strict):
    passed: bool = Field(alias="pass")
    main_instructions: OrigInst


class OccupancyCheck(Strict):
    passed: bool = Field(alias="pass")
    ctas_per_sm: OrigInst


class Checks(Strict):
    """The five blocking checks (Spec 4.4). None: the call stopped before it ran."""

    output: OutputCheck | None = None
    records: RecordsCheck | None = None
    overhead: OverheadCheck | None = None
    structure: StructureCheck | None = None
    occupancy: OccupancyCheck | None = None


class InputsInfo(Strict):
    probe_sha256: str
    run_sha256: str
    sources: dict[str, str]


class TraceCover(Strict):
    """How much of the full record set the Perfetto file shows per warp (UI 4.5)."""

    slices_exported: int
    slices_total: int
    sms_in_detail: tuple[int, ...]


class FilesInfo(Strict):
    """Where the artifacts are. Every other key is a file name with its size in bytes."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, int]

    host: str
    dir: str
    trace_covers: TraceCover | None = None


class Summary(Strict):
    """The whole of summary.json."""

    schema_: Literal[1] = Field(default=1, alias="schema")
    code: ExitCode
    kernel: KernelInfo
    env: EnvInfo
    time: TimeInfo
    per_gpu: tuple[GpuSummary, ...]
    checks: Checks
    # Marked but not blocked: register spills (Spec 4.4). The shape of one
    # flag is fixed by the change that first produces them.
    flags: tuple[dict[str, Any], ...] = ()
    inputs: InputsInfo
    files: FilesInfo
