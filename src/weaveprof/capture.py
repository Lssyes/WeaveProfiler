"""Capability: collect kernel windows and hardware counters for one run (Spec 4.1 item 4).

Responsible for: the command that wraps a run in the vendor's collector;
reading back kernel windows and hardware data; deleting the raw collection
once it has been read.
Not responsible for: how any vendor's collector works (platforms); choosing
GPUs; deciding whether to elevate: the mode is a parameter and nothing is
remembered between calls (Spec 4.3).

The collector is started from inside the run. The command this module hands
out starts the engine's own small launcher; the launcher runs after the
caller's `wrap`, so the GPUs a lock inside `wrap` selected are visible in
its environment, and only then asks the vendor for the collector command
(UI 1.4). The engine never needs to know the GPUs before the run starts.

If hardware data was asked for and cannot be collected, that is an error.
There is no silent downgrade and no synthetic curve.

Not implemented yet: the launcher and trace-only collection arrive in
rw/08-launch, hardware counters in rw/14-hardware.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms.base import Platform


def command_prefix(
    platform: Platform, mode: HardwareMode, trace_only: bool, raw_dir: Path
) -> list[str]:
    """The command to put in front of the tested program: it starts `launch`."""
    raise NotImplementedError("capture.command_prefix arrives in rw/08-launch")


def launch(
    platform: Platform, mode: HardwareMode, trace_only: bool, raw_dir: Path, command: Sequence[str]
) -> NoReturn:
    """Inside the run: start the vendor's collector around `command` and become it."""
    raise NotImplementedError("capture.launch arrives in rw/08-launch")


def read(platform: Platform, raw_dir: Path) -> CaptureData:
    """Extract kernel windows and hardware data, then delete the raw collection."""
    raise NotImplementedError("capture.read arrives in rw/08-launch")


def available(platform: Platform, mode: HardwareMode) -> tuple[bool, str]:
    """Whether `mode` works on this machine right now, and if not, why (UI 3.4)."""
    raise NotImplementedError("capture.available arrives in rw/14-hardware")
