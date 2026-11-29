"""What a device and a vendor are (Spec 9).

Responsible for: the shape of a device description (pure data, one JSON file
per device) and the interface a vendor implements (how to collect, how to
get kernel windows and counters).
Not responsible for: any particular device or vendor.

Adding a device of a known vendor is adding one JSON file. Adding a vendor is
adding one module that implements Vendor.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import Field

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData


class Platform(Strict):
    """One device. Fields are added by the change that first needs them."""

    name: str
    vendor: str  # selects the Vendor implementation
    arch: str  # as the vendor's compiler names it
    sm_count: int = Field(gt=0)
    warp_size: int = Field(gt=0)
    # Regular expressions matched against the vendor's disassembly.
    main_instructions: tuple[str, ...]  # must be equal in number before and after (Spec 4.4)
    stack_read: str  # register spills show up as these two (Spec 4.4)
    stack_write: str


class Vendor(Protocol):
    name: str

    def capture_prefix(
        self, mode: HardwareMode, trace_only: bool, gpus: Sequence[int], raw_dir: Path
    ) -> list[str]:
        """Command placed in front of the tested program to collect one run.

        `trace_only` asks for kernel start and end times without hardware
        counters; the timed runs use it to measure kernel durations (UI 1.7).
        """

    def extract(self, raw_dir: Path, platform: Platform) -> CaptureData:
        """Kernel windows and hardware data from what the collector wrote."""

    def can_capture(self, mode: HardwareMode) -> tuple[bool, str]:
        """Whether this mode works on this machine right now, and why not (UI 3.4)."""
