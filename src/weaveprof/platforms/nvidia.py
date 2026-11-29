"""The NVIDIA vendor module.

Responsible for: collecting with `nsys` (trace only, direct, or with the
collector alone elevated), reading kernel windows and GPU metrics from its
export, and deleting the raw collection afterwards (Spec 4.1 item 4).
Not responsible for: deciding whether to elevate (the caller passes the
mode), or choosing GPUs.

Not implemented yet: arrives in rw/11-capture.
"""

from collections.abc import Sequence
from pathlib import Path

from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms.base import Platform


class Nvidia:
    name = "nvidia"

    def capture_prefix(
        self, mode: HardwareMode, trace_only: bool, gpus: Sequence[int], raw_dir: Path
    ) -> list[str]:
        raise NotImplementedError("nvidia.capture_prefix arrives in rw/11-capture")

    def extract(self, raw_dir: Path, platform: Platform) -> CaptureData:
        raise NotImplementedError("nvidia.extract arrives in rw/11-capture")

    def can_capture(self, mode: HardwareMode) -> tuple[bool, str]:
        raise NotImplementedError("nvidia.can_capture arrives in rw/11-capture")
