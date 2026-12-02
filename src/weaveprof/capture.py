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
import pwd
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

import weaveprof
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms import vendor_of
from weaveprof.platforms.base import Platform

LAUNCH_FILE = "launch.json"  # in the raw directory: what the launcher saw inside the run
# In the run's out_dir (beside raw, which `read` deletes): what the launcher found about a
# raised collector when it started it (summary.json's env.hardware: no second check).
COLLECTOR_FILE = "collector.json"
ENV_FILE = "env.json"  # in the raw directory, 0600: the program's environment, while it starts
NOT_THE_CALLER = 97  # the exit status of a program step that refused to start (`_enter`)
RAW_DIR = "raw"  # inside the run's out_dir: the runner's search for secrets sees the report
_ENGINE_ROOT = str(Path(weaveprof.__file__).resolve().parent.parent)


def command_prefix(
    platform: Platform,
    mode: HardwareMode,
    trace_only: bool,
    out_dir: Path,
    full_sudo: bool = False,
) -> list[str]:
    """The command to put in front of the tested program: it starts `launch`. The raw
    collection goes in the run's `out_dir` (RAW_DIR), so that the runner's search for
    secrets in what a run left covers the collector's report too, before `read`
    deletes it."""
    starter = (
        f"import sys; sys.path.insert(0, {_ENGINE_ROOT!r}); "
        "from weaveprof import capture; capture._main()"
    )
    flags = (["--trace-only"] if trace_only else []) + (["--full-sudo"] if full_sudo else [])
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
    platform: Platform,
    mode: HardwareMode,
    trace_only: bool,
    raw_dir: Path,
    command: Sequence[str],
    full_sudo: bool = False,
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
    if hardware and mode == HardwareMode.SUDO:  # what the summary says about it, found now
        facts = vendor.collector_facts(mode, platform, full_sudo)
        (raw_dir.parent / COLLECTOR_FILE).write_text(json.dumps(facts, indent=1))
    collector = vendor.collector_command(
        mode, trace_only, os.environ, raw_dir, platform, devices, full_sudo
    )
    program = list(command)
    if hardware and mode == HardwareMode.SUDO:
        env_file = raw_dir / ENV_FILE
        handle = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(handle, "w") as f:
            json.dump(dict(os.environ), f)
        uid, gid = os.getuid(), os.getgid()  # from the process, never from $USER
        groups = _login_groups(uid, gid)
        enter = (
            f"import sys; sys.path.insert(0, {_ENGINE_ROOT!r}); "
            "from weaveprof import capture; capture._enter()"
        )
        program = [
            sys.executable,
            "-I",
            "-c",
            enter,
            "--uid",
            str(uid),
            "--gid",
            str(gid),
            "--groups",
            ",".join(map(str, groups)),
            "--env",
            str(env_file),
            "--keep",
            ",".join(vendor.collector_variables),
            "--",
            *command,
        ]
    seen = {
        "visible_devices": os.environ.get(vendor.devices_variable),
        "hardware_devices": devices,
        "mode": mode.value if hardware else HardwareMode.OFF.value,
        "collector": collector,
        "pid": os.getpid(),
    }
    (raw_dir / LAUNCH_FILE).write_text(json.dumps(seen, indent=1))
    os.execvp(collector[0], [*collector, *program])


def _enter(argv: Sequence[str] | None = None) -> NoReturn:
    """The program's first step under a raised collector (`sudo`), as the process the
    collector started: check it is the caller and nothing more, put the run's environment
    back, and become the program (review 23).

    Refuses to start the program (exit NOT_THE_CALLER, the reasons on standard error) when
    any of these is not so: real, effective and saved uid and gid are the caller's; the
    supplementary groups are the caller's login groups, without 0; no capability is
    permitted, effective or ambient; no file descriptor beyond 0, 1 and 2 is open on a
    path the caller could not open. The environment is the run's allow-list, read from
    the 0600 file and the file deleted at once, plus, by name, what the collector set for
    its injection; nothing else of the collector's environment (sudo's HOME, USER,
    SUDO_COMMAND) is kept."""
    args = list(sys.argv[1:] if argv is None else argv)
    end = args.index("--")
    options = dict(zip(args[:end:2], args[1:end:2], strict=True))
    command = args[end + 1 :]
    wrong = not_the_caller(
        int(options["--uid"]),
        int(options["--gid"]),
        {int(g) for g in options["--groups"].split(",") if g},
    )
    if wrong:
        sys.stderr.write("weaveprof: the program was not started: " + "; ".join(wrong) + "\n")
        os._exit(NOT_THE_CALLER)
    path = Path(options["--env"])
    env = json.loads(path.read_text())
    path.unlink()
    os.execvpe(command[0], command, injected(env, os.environ, options["--keep"].split(",")))


def not_the_caller(uid: int, gid: int, groups: set[int]) -> list[str]:
    """What about this process is not the caller (empty when nothing). Where the system has
    no saved ids or /proc (not Linux), what it has is checked."""
    found = []
    uids = os.getresuid() if hasattr(os, "getresuid") else (os.getuid(), os.geteuid())
    gids = os.getresgid() if hasattr(os, "getresgid") else (os.getgid(), os.getegid())
    if set(uids) != {uid}:
        found.append(f"uids (real, effective, saved) {list(uids)}, not {uid}")
    if set(gids) != {gid}:
        found.append(f"gids (real, effective, saved) {list(gids)}, not {gid}")
    have = set(os.getgroups())
    if 0 in have - ({gid} if gid == 0 else set()) or have - {gid} != groups - {gid}:
        found.append(f"supplementary groups {sorted(have)}, not {sorted(groups)}")
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            name, _, value = line.partition(":")
            if name in ("CapPrm", "CapEff", "CapAmb") and int(value.strip(), 16):
                found.append(f"{name} {value.strip()}")
    fds = Path("/proc/self/fd")
    if fds.is_dir():
        for fd in sorted(fds.iterdir(), key=lambda p: int(p.name)):
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            path = Path(target)
            if int(fd.name) > 2 and target.startswith("/") and not target.startswith("/proc/"):
                if path.exists() and not os.access(path, os.R_OK):
                    found.append(f"descriptor {fd.name} is open on {target}, not the caller's")
    return found


def injected(env: dict[str, str], collector_env: Mapping[str, str], keep: Sequence[str]) -> dict:
    """The run's environment plus, by name, what the collector set for its injection: a
    name in `keep` ending in "_" is a prefix, any other is the whole name. LD_PRELOAD keeps
    both: the collector's first."""
    found = dict(env)
    for name, value in collector_env.items():
        if any(name.startswith(k) if k.endswith("_") else name == k for k in keep if k):
            both = name == "LD_PRELOAD" and env.get(name)
            found[name] = f"{value} {env[name]}" if both else value
    return found


def _login_groups(uid: int, gid: int) -> list[int]:
    """The caller's login groups: what a collector that starts the program as the caller
    gives it. Where those are not to be had (not Linux), the process's own."""
    if sys.platform.startswith("linux"):
        return sorted(set(os.getgrouplist(pwd.getpwuid(uid).pw_name, gid)))
    return sorted(set(os.getgroups()))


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


def available(platform: Platform, mode: HardwareMode, full_sudo: bool = False) -> tuple[bool, str]:
    """Whether `mode` works on this machine right now, and if not, why (UI 3.4)."""
    return vendor_of(platform).available(mode, platform, full_sudo)


def stray_reports(platform: Platform, since: float) -> list[str]:
    """What a raised collector wrote outside the run's directory since `since`."""
    return vendor_of(platform).stray_reports(since)


def full_sudo(platform: Platform) -> bool:
    """Whether the caller may run any command with sudo without a password: asked once per
    call (the pipeline), in a mode that runs nothing as root; the launcher is told."""
    return vendor_of(platform).full_sudo()


def collector_facts(platform: Platform, mode: HardwareMode, full_sudo: bool = False) -> dict:
    """Which collector `mode` uses, and what about it the summary says (env.hardware)."""
    return vendor_of(platform).collector_facts(mode, platform, full_sudo)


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
        "--full-sudo" in options,
    )


_VALUED = ("--platform", "--mode", "--raw")
