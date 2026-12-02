"""What a device and a vendor are (Spec 9).

Responsible for: the shape of a device description (pure data, one JSON file
per device) and the interface a vendor implements (how to collect, how to
get kernel windows and counters).
Not responsible for: any particular device or vendor.

Adding a device of a known vendor is adding one JSON file. Adding a vendor is
adding one module that implements Vendor.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData, Instance


class UnitLimits(Strict):
    """What one compute unit holds at most: how many CTAs of a kernel fit on it
    follows from these (Spec 4.4 occupancy)."""

    threads: int
    ctas: int
    registers: int
    register_unit: int  # a warp's registers are given out in multiples of this
    shared: int  # bytes of shared memory, with the most of the unit's memory given to it
    shared_unit: int  # a CTA's shared memory is given out in multiples of this many bytes
    shared_reserved: int  # bytes the system keeps out of each CTA's shared memory


class HardwareCurve(Strict):
    """One curve of the hardware panel and the summary (UI 4.2 `curves`): which of the
    collector's metrics make it, and the factor that turns their sum into percent of
    what this device can do (Spec 4.2: calibrated on the device)."""

    name: str  # tensor_active_pct, sm_active_pct, memory_bw_pct, link_tx_pct, link_rx_pct
    metrics: tuple[str, ...]  # the collector's metric names, summed
    scale: float = 1.0


class Platform(Strict):
    """One device.

    A field is added by the change that first reads it, together with its
    value for every device file.
    """

    name: str
    vendor: str  # selects the Vendor implementation
    archs: tuple[str, ...]  # architectures of compiled code this device runs, the best first
    warp_size: int
    compute_units: int  # how many the device has (SMs): the figure shows the ones that ran nothing
    # Instructions whose number the instrumented build must not change (Spec 4.4
    # structure): matrix operations and asynchronous copies, as the vendor's
    # disassembly names them, without modifiers.
    main_instructions: tuple[str, ...]
    # Synchronization instructions: their numbers are shown in the summary, never
    # checked. A static count moves with code layout (review 19 item 3).
    sync_instructions: tuple[str, ...]
    unit: UnitLimits
    # Hardware counters (PR 14): the collector's metric set for this device, how often
    # it samples, and the curves made from it.
    metric_set: str
    metric_frequency_hz: int
    # The collector `sudo` may run, by its full path (never the first on PATH); None: the
    # sudo mode is not offered on this device.
    sudo_collector: str | None
    curves: tuple[HardwareCurve, ...]


class Vendor(Protocol):
    name: str
    # Environment variables a program on this vendor's devices needs from the
    # engine's environment, passed through the runner's allow-list. A name
    # ending in "_" stands for every variable that starts with it.
    environment: tuple[str, ...]
    # The variable that says which devices a program sees: the launcher reads it inside
    # the run, after `wrap` (a lock) has set it (UI 1.4).
    devices_variable: str

    # What the collector sets in the environment of the program it starts; kept when the
    # program's own environment is put back after a raised collector (a prefix ends in "_").
    collector_variables: tuple[str, ...]

    def collector_command(
        self,
        mode: HardwareMode,
        trace_only: bool,
        env: Mapping[str, str],
        raw_dir: Path,
        platform: Platform,
        devices: Sequence[tuple[int, str]] = (),
        full_sudo: bool = False,
    ) -> list[str]:
        """The collector command to put in front of the tested program.

        Called from inside the run, after the caller's `wrap` has taken
        effect: which GPUs the run uses is read from `env` at that moment,
        because a lock inside `wrap` chooses them only then (UI 1.4).
        `trace_only` asks for kernel start and end times without hardware
        counters; the timed runs use it to measure kernel durations (UI 1.7).
        Otherwise `devices` (from `hardware_devices`) are sampled, in `mode`.
        """

    def hardware_devices(self, env: Mapping[str, str]) -> list[tuple[int, str]]:
        """The devices the run sees, as (the collector's index, UUID)."""

    def read(
        self,
        raw_dir: Path,
        platform: Platform,
        visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (),
    ) -> CaptureData:
        """Kernel windows and hardware data from what the collector wrote (the caller
        deletes it). `visible_devices` is what the launcher saw inside the run;
        `devices`, the ones it asked to sample."""

    def stray_reports(self, since: float) -> list[str]:
        """Reports a raised collector wrote outside the run's directory since `since`
        (the caller cannot remove them; they are said)."""

    def full_sudo(self) -> bool:
        """Whether the caller may run any command with sudo without a password (asked once
        per call, by the pipeline, in a mode that runs nothing as root)."""

    def available(
        self, mode: HardwareMode, platform: Platform, full_sudo: bool = False
    ) -> tuple[bool, str]:
        """Whether this mode works on this machine right now, and why not (UI 3.4)."""

    def collector_facts(
        self, mode: HardwareMode, platform: Platform, full_sudo: bool = False
    ) -> dict:
        """What summary.json says about the collector this mode uses."""

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        """Every kernel function compiled into the files, for every architecture
        they hold code for; a file with no device code gives none. The tags of
        the probes are read from the recorder's stores (UI 2.4 item 9)."""
