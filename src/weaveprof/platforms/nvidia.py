"""The NVIDIA vendor module.

Responsible for: collecting with `nsys` (trace only, direct, or with the
collector alone elevated), reading kernel windows and GPU metrics from its
export, and deleting the raw collection afterwards (Spec 4.1 item 4).
Not responsible for: deciding whether to elevate (the caller passes the
mode), or choosing GPUs: it reads them from the environment of the run.

Not implemented yet.
"""

from collections.abc import Mapping
from pathlib import Path

from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms.base import Platform


class Nvidia:
    name = "nvidia"
    # The toolkit's location, which devices are visible, and the rest of the
    # CUDA_ and NVIDIA_ variables. Some of them can hold a credential (NVIDIA_API_KEY):
    # the runner leaves out any name that looks like a secret's, prefix or not.
    environment = ("CUDA_", "NVIDIA_")

    def collector_command(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str], raw_dir: Path
    ) -> list[str]:
        raise NotImplementedError("nvidia.collector_command is not implemented yet")

    def read(self, raw_dir: Path, platform: Platform) -> CaptureData:
        raise NotImplementedError("nvidia.read is not implemented yet")

    def available(self, mode: HardwareMode) -> tuple[bool, str]:
        raise NotImplementedError("nvidia.available is not implemented yet")
