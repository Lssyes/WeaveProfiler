"""Capability: collect kernel windows and hardware counters for one run (Spec 4.1 item 4).

Responsible for: the command that wraps a run in the vendor's collector;
reading back kernel windows and hardware data; deleting the raw collection
once it has been read.
Not responsible for: how any vendor's collector works (platforms); deciding
whether to elevate: the mode is a parameter and nothing is remembered
between calls (Spec 4.3).

If hardware data was asked for and cannot be collected, that is an error.
There is no silent downgrade and no synthetic curve.

Not implemented yet: arrives in rw/11-capture.
"""

from collections.abc import Sequence
from pathlib import Path

from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms.base import Platform


def command_prefix(
    platform: Platform, mode: HardwareMode, trace_only: bool, gpus: Sequence[int], raw_dir: Path
) -> list[str]:
    """The collector command to put in front of the tested program."""
    raise NotImplementedError("capture.command_prefix arrives in rw/11-capture")


def read(platform: Platform, raw_dir: Path) -> CaptureData:
    """Extract kernel windows and hardware data, then delete the raw collection."""
    raise NotImplementedError("capture.read arrives in rw/11-capture")


def available(platform: Platform, mode: HardwareMode) -> tuple[bool, str]:
    """Whether `mode` works on this machine right now, and if not, why (UI 3.4)."""
    raise NotImplementedError("capture.available arrives in rw/11-capture")
