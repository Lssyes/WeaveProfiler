"""What a device and a vendor are (Spec 9).

Responsible for: the shape of a device description (pure data, one JSON file
per device) and the interface a vendor implements (how to collect, how to
get kernel windows and counters).
Not responsible for: any particular device or vendor.

Adding a device of a known vendor is adding one JSON file. Adding a vendor is
adding one module that implements Vendor.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData


class Platform(Strict):
    """One device.

    A field is added by the change that first reads it, together with its
    value for every device file.
    """

    name: str
    vendor: str  # selects the Vendor implementation


class Vendor(Protocol):
    name: str
    # Environment variables a program on this vendor's devices needs from the
    # engine's environment, passed through the runner's allow-list. A name
    # ending in "_" stands for every variable that starts with it.
    environment: tuple[str, ...]
    # The variable that says which devices a program sees: the launcher reads it inside
    # the run, after `wrap` (a lock) has set it (UI 1.4).
    devices_variable: str

    def collector_command(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str], raw_dir: Path
    ) -> list[str]:
        """The collector command to put in front of the tested program.

        Called from inside the run, after the caller's `wrap` has taken
        effect: which GPUs the run uses is read from `env` at that moment,
        because a lock inside `wrap` chooses them only then (UI 1.4).
        `trace_only` asks for kernel start and end times without hardware
        counters; the timed runs use it to measure kernel durations (UI 1.7).
        """

    def read(self, raw_dir: Path, platform: Platform, visible_devices: str | None) -> CaptureData:
        """Kernel windows and hardware data from what the collector wrote (the caller
        deletes it). `visible_devices` is what the launcher saw inside the run."""

    def available(self, mode: HardwareMode) -> tuple[bool, str]:
        """Whether this mode works on this machine right now, and why not (UI 3.4)."""
