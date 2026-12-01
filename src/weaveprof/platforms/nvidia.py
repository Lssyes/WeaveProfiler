"""The NVIDIA vendor module.

Responsible for: collecting with `nsys` (trace only, direct, or with the
collector alone elevated), reading kernel windows and GPU metrics from its
export, and deleting the raw collection afterwards (Spec 4.1 item 4).
Not responsible for: deciding whether to elevate (the caller passes the
mode), or choosing GPUs: it reads them from the environment of the run.

Done so far: the CUDA trace without hardware counters and without elevation
(the `off` mode, and `trace_only`): kernel start and end times of every
process of the run, limited to the call the helper marks with
cuProfilerStart and cuProfilerStop. Hardware counters (`direct`, `sudo`)
come with PR 14.
"""

import shutil
import sqlite3
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms.base import Platform

REPORT = "collect"  # the collector's file in the raw directory: collect.nsys-rep, collect.sqlite
KERNEL = np.dtype(
    [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")]
)


class Nvidia:
    name = "nvidia"
    # The toolkit's location, which devices are visible, and the rest of the
    # CUDA_ and NVIDIA_ variables. Some of them can hold a credential (NVIDIA_API_KEY):
    # the runner leaves out any name that looks like a secret's, prefix or not.
    environment = ("CUDA_", "NVIDIA_")
    devices_variable = "CUDA_VISIBLE_DEVICES"

    def collector_command(
        self, mode: HardwareMode, trace_only: bool, env: Mapping[str, str], raw_dir: Path
    ) -> list[str]:
        if mode != HardwareMode.OFF and not trace_only:
            raise NotImplementedError("hardware counters (direct, sudo) come with PR 14")
        return [
            _nsys(),
            "profile",
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",  # only the call the helper marks
            "--capture-range-end=stop",
            "--force-overwrite=true",
            f"--output={raw_dir / REPORT}",
        ]

    def read(self, raw_dir: Path, platform: Platform, visible_devices: str | None) -> CaptureData:
        database = raw_dir / f"{REPORT}.sqlite"
        if not database.exists():
            subprocess.run(
                [
                    _nsys(),
                    "export",
                    "--type=sqlite",
                    "--force-overwrite=true",
                    f"--output={database}",
                    str(raw_dir / f"{REPORT}.nsys-rep"),
                ],
                check=True,
                capture_output=True,
            )
        kernels, names, mangled = _kernels(database)
        return CaptureData("nsys cuda trace", visible_devices, kernels, names, mangled)

    def available(self, mode: HardwareMode) -> tuple[bool, str]:
        if mode != HardwareMode.OFF:
            return False, "hardware counters (direct, sudo) are not implemented yet (PR 14)"
        found = shutil.which("nsys")
        return (True, f"nsys at {found}") if found else (False, "nsys is not on PATH")


def _nsys() -> str:
    found = shutil.which("nsys")
    if not found:
        raise FileNotFoundError("nsys is not on PATH")
    return found


def _kernels(database: Path) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Every kernel launch the trace holds, with its name, from nsys's SQLite export.
    Names are told apart by their mangled form (what a compiled file's symbols are, for
    finding the instance that holds the probes); each also has its demangled form.
    The global pid is nsys's: the process id is in bits 24 and up."""
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return np.zeros(0, KERNEL), (), ()
        rows = db.execute(
            "SELECT k.globalPid, k.deviceId, k.start, k.end, m.value, d.value"
            " FROM CUPTI_ACTIVITY_KIND_KERNEL AS k"
            " JOIN StringIds AS m ON m.id = k.mangledName"
            " JOIN StringIds AS d ON d.id = k.demangledName"
            " ORDER BY k.start"
        ).fetchall()
    demangled = dict(zip((row[4] for row in rows), (row[5] for row in rows), strict=True))
    mangled = tuple(demangled)  # in order of first start
    index = {name: i for i, name in enumerate(mangled)}
    kernels = np.zeros(len(rows), KERNEL)
    for i, (gpid, device, start, end, name, _) in enumerate(rows):
        kernels[i] = ((gpid >> 24) & 0xFFFFFF, device, start, end, index[name])
    return kernels, tuple(demangled[m] for m in mangled), mangled
