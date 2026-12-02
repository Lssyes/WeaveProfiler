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

The launcher runs in the tested program's environment (the runner's
allow-list), whose PYTHONPATH holds only the helper. So it is the engine's
own interpreter in isolated mode, given the engine's directory explicitly:
nothing of the program's Python, and the helper's partial `weaveprof`
package, can shadow the engine. It writes what it saw (launch.json in the
raw directory) and becomes the collector, which runs the program.

If hardware data was asked for and cannot be collected, that is an error.
There is no silent downgrade and no synthetic curve.
"""

import json
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

import weaveprof
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms import vendor_of
from weaveprof.platforms.base import Platform

LAUNCH_FILE = "launch.json"  # in the raw directory: what the launcher saw inside the run
ENV_FILE = "env.json"  # in the raw directory, 0600: the program's environment, while it starts
# The program's first step when the collector runs raised (`sudo`): as the caller, put the
# run's environment back (sudo cleared it), keep what the collector set for its injection,
# delete the file, and become the program.
_RESTORE = (
    "import json, os, sys\n"
    "path, keep, *command = sys.argv[1:]\n"
    "env = json.load(open(path))\n"
    "os.unlink(path)\n"
    "for name, value in os.environ.items():\n"
    "    if name.startswith(tuple(keep.split(','))):\n"
    "        both = name == 'LD_PRELOAD' and env.get(name)\n"
    "        env[name] = value + ' ' + env[name] if both else value\n"
    "os.execvpe(command[0], command, env)\n"
)
RAW_DIR = "raw"  # inside the run's out_dir: the runner's search for secrets sees the report
_ENGINE_ROOT = str(Path(weaveprof.__file__).resolve().parent.parent)


def command_prefix(
    platform: Platform, mode: HardwareMode, trace_only: bool, out_dir: Path
) -> list[str]:
    """The command to put in front of the tested program: it starts `launch`. The raw
    collection goes in the run's `out_dir` (RAW_DIR), so that the runner's search for
    secrets in what a run left covers the collector's report too, before `read`
    deletes it."""
    starter = (
        f"import sys; sys.path.insert(0, {_ENGINE_ROOT!r}); "
        "from weaveprof import capture; capture._main()"
    )
    flags = ["--trace-only"] if trace_only else []
    return [
        sys.executable,
        "-I",
        "-c",
        starter,
        "--platform",
        platform.model_dump_json(),
        "--mode",
        mode.value,
        *flags,
        "--raw",
        str(out_dir / RAW_DIR),
        "--",
    ]


def launch(
    platform: Platform, mode: HardwareMode, trace_only: bool, raw_dir: Path, command: Sequence[str]
) -> NoReturn:
    """Inside the run: start the vendor's collector around `command` and become it.

    With hardware data asked for, the devices to sample are worked out here, as the
    caller. With `sudo` only the collector is raised (it starts the program as the
    caller); the program's environment, which sudo clears, goes through a file
    only the caller can read, never through the command line: other users see
    command lines, and run.json's `env` may hold a credential (PR 14)."""
    raw_dir.mkdir(mode=0o700, parents=True, exist_ok=True)  # the owner's only, as the
    raw_dir.chmod(0o700)  # runner's directories: whatever the umask, also if it was there
    vendor = vendor_of(platform)
    hardware = mode != HardwareMode.OFF and not trace_only
    devices = vendor.hardware_devices(os.environ) if hardware else []
    collector = vendor.collector_command(mode, trace_only, os.environ, raw_dir, platform, devices)
    program = list(command)
    if hardware and mode == HardwareMode.SUDO:
        env_file = raw_dir / ENV_FILE
        handle = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(handle, "w") as f:
            json.dump(dict(os.environ), f)
        keep = ",".join(vendor.collector_variables)
        program = [sys.executable, "-I", "-c", _RESTORE, str(env_file), keep, *command]
    seen = {
        "visible_devices": os.environ.get(vendor.devices_variable),
        "hardware_devices": devices,
        "mode": mode.value if hardware else HardwareMode.OFF.value,
        "collector": collector,
        "pid": os.getpid(),
    }
    (raw_dir / LAUNCH_FILE).write_text(json.dumps(seen, indent=1))
    os.execvp(collector[0], [*collector, *program])


def raw_files(out_dir: Path) -> list[Path]:
    """The raw collection's files, to search for secrets before `read` deletes them. A
    collector's report can hold other processes' environments (the trace tool does,
    on a machine shared with them): it never leaves the run's directory, and what is found in it is
    reported by name only."""
    raw_dir = out_dir / RAW_DIR
    return sorted(p for p in raw_dir.rglob("*") if p.is_file()) if raw_dir.exists() else []


def read(platform: Platform, out_dir: Path) -> CaptureData:
    """Extract kernel windows and hardware data, then delete the raw collection, also
    when reading fails."""
    raw_dir = out_dir / RAW_DIR
    try:
        seen = json.loads((raw_dir / LAUNCH_FILE).read_text())
        devices = [tuple(d) for d in seen.get("hardware_devices", [])]
        return vendor_of(platform).read(raw_dir, platform, seen.get("visible_devices"), devices)
    finally:
        shutil.rmtree(raw_dir, ignore_errors=True)


def match_processes(data: CaptureData, processes: Sequence[dict]) -> dict[int, dict]:
    """Which card each traced process used, by its process id: the trace numbers devices
    as each process saw them, the helper's result.json says which card that was (UUID,
    bus). No visible-devices variable is parsed. A process is expected on one device
    (UI 1.8 item 2): `one_device` says whether the trace agrees."""
    by_pid = {int(p["pid"]): p for p in processes if "pid" in p}
    found = {}
    for pid in sorted(set(data.kernels["pid"].tolist())):
        mine = data.kernels[data.kernels["pid"] == pid]
        devices = sorted(set(mine["device"].tolist()))
        found[pid] = {
            "device": by_pid.get(pid, {}).get("device"),  # None: no result.json from this pid
            "trace_devices": devices,
            "one_device": len(devices) == 1,
            "kernels": len(mine),
        }
    return found


def profiled_launches(data: CaptureData, mangled: str, pids: Sequence[int]) -> dict[int, Any]:
    """Per process of the run: the durations (ns) of the profiled kernel's launches in its
    traced range, in order. The kernel is told by its mangled name, the compiled
    instance's (other kernels in the range are left out); a process that launched it
    none of the times has an empty array. Whether the counts fit the range is the
    checks' (`checks.launches_per_call`)."""
    named = [i for i, name in enumerate(data.mangled) if name == mangled]
    mine = data.kernels[np.isin(data.kernels["name"], named)]
    return {pid: (mine["end"] - mine["start"])[mine["pid"] == pid] for pid in sorted(set(pids))}


def profiled_windows(data: CaptureData, mangled: str, pid: int) -> list[tuple[int, int]]:
    """One process's launches of the profiled kernel in the traced range: (start, end), ns on
    the collector's clock, in order. The hardware samples are on that clock too."""
    named = [i for i, name in enumerate(data.mangled) if name == mangled]
    mine = data.kernels[np.isin(data.kernels["name"], named) & (data.kernels["pid"] == pid)]
    mine = np.sort(mine, order="start")
    return [(int(s), int(e)) for s, e in zip(mine["start"], mine["end"], strict=True)]


def available(platform: Platform, mode: HardwareMode) -> tuple[bool, str]:
    """Whether `mode` works on this machine right now, and if not, why (UI 3.4)."""
    return vendor_of(platform).available(mode)


def _main(argv: Sequence[str] | None = None) -> NoReturn:
    """The launcher's command line, as command_prefix writes it."""
    args = list(sys.argv[1:] if argv is None else argv)
    end = args.index("--")
    options, command = args[:end], args[end + 1 :]
    value = {options[i]: options[i + 1] for i in range(len(options) - 1) if options[i] in _VALUED}
    launch(
        Platform.model_validate_json(value["--platform"]),
        HardwareMode(value["--mode"]),
        "--trace-only" in options,
        Path(value["--raw"]),
        command,
    )


_VALUED = ("--platform", "--mode", "--raw")
