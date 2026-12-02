"""What a device and a vendor are (Spec 9).

Responsible for: the shape of a device description (pure data, one JSON file
per device) and the interface a vendor implements (how to collect, how to
get kernel windows and counters).
Not responsible for: any particular device or vendor.

Adding a device of a known vendor is adding one JSON file. Adding a vendor is
adding one module that implements Vendor.
"""

import os
import re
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
    # The sysctl `sudo` may run to read fs.protected_symlinks and fs.protected_regular where
    # the caller cannot (root's 0600), by its full path; read-only, those two names only.
    sudo_sysctl: str | None = None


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
    # The raised collector's temporary directory, by name, inside the run's raw directory, and
    # the directories made in it beforehand, as the caller.
    raised_temp: str
    raised_precreated: tuple[str, ...]
    # The tree the collector shares between all its runs on a machine; names of what it makes
    # (base names); the full paths of what it may leave outside its temporary directory while
    # it collects (accepted under conditions: capture.after_raised).
    raised_shared_tree: str
    raised_family: re.Pattern
    raised_transient: tuple[re.Pattern, ...]
    # The variable by which the collector tells its injection where its temporary files are.
    agent_temp_variable: str

    def collector_command(
        self,
        mode: HardwareMode,
        trace_only: bool,
        env: Mapping[str, str],
        raw_dir: Path,
        platform: Platform,
        devices: Sequence[tuple[int, str]] = (),
        full_sudo: bool = False,
        collector: str | None = None,
    ) -> list[str]:
        """The collector command to put in front of the tested program.

        Called from inside the run, after the caller's `wrap` has taken
        effect: which GPUs the run uses is read from `env` at that moment,
        because a lock inside `wrap` chooses them only then (UI 1.4).
        `trace_only` asks for kernel start and end times without hardware
        counters; the timed runs use it to measure kernel durations (UI 1.7).
        Otherwise `devices` (from `hardware_devices`) are sampled, in `mode`;
        a raised collector is `collector` (from `collector_facts`) when given.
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

    def raised_output(self, log: str, raw_dir: Path, output: str) -> list[dict]:
        """What a raised collector's own output in the run's log says went wrong: a file
        it wrote outside `raw_dir`, a report that is not `output`'s, a file it could not
        create, or nothing said about where it wrote. Empty when nothing."""

    def full_sudo(self) -> bool:
        """Whether the caller may run any command with sudo without a password (asked once
        per call, by the pipeline, in a mode that runs nothing as root)."""

    def available(
        self, mode: HardwareMode, platform: Platform, full_sudo: bool = False
    ) -> tuple[bool, str]:
        """Whether this mode works on this machine right now, and why not (UI 3.4)."""

    def protected_by_sudo(self, platform: Platform, full_sudo: bool) -> dict:
        """fs.protected_symlinks and fs.protected_regular read with the description's sysctl
        under sudo (only with full sudo), and how; None for a value not read."""

    def collector_facts(
        self, mode: HardwareMode, platform: Platform, full_sudo: bool = False
    ) -> dict:
        """What summary.json says about the collector this mode uses."""

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        """Every kernel function compiled into the files, for every architecture
        they hold code for; a file with no device code gives none. The tags of
        the probes are read from the recorder's stores (UI 2.4 item 9)."""


def file_facts(st: os.stat_result) -> dict:
    """What a file's `lstat` says, for a person: owner, group, mode, and who may read it by
    its mode bits (the directories above it may narrow that further)."""
    mode = st.st_mode & 0o7777
    if mode & 0o004:
        readable = "every user of this machine (by its mode bits)"
    elif mode & 0o040:
        readable = f"its owner and group {st.st_gid}"
    else:
        readable = "its owner (and root)"
    return {"uid": st.st_uid, "gid": st.st_gid, "mode": oct(mode)[2:], "readable_by": readable}
