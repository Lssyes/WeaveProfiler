"""Capability: collect kernel windows and hardware counters for one run (Spec 4.1 item 4).

Responsible for: the command that wraps a run in the vendor's collector;
reading back kernel windows and hardware data; deleting the raw collection
once it has been read.
Not responsible for: how any vendor's collector works (platforms); choosing
GPUs; deciding whether to elevate: the mode is a parameter and nothing is
remembered between calls (Spec 4.3), but for the sudo mode's off mark (below).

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

With `sudo` (review 24), after the raised run: what the collector printed must
say it wrote only in the run's directory, nothing new of root's may be under
/tmp or /var/tmp, and the run's raw directory must be removable by the caller
(`after_raised`, `remove_raw`). If any of that fails, the run's results are not
used and the sudo mode is turned off on this machine (`turn_sudo_off`): the one
thing remembered between calls, in the caller's own 0700 cache directory, until
a person deletes it.
"""

import json
import os
import pwd
import shutil
import socket
import stat
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

import weaveprof
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData
from weaveprof.platforms import vendor_of
from weaveprof.platforms.base import Platform, file_facts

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
    raised = None
    if hardware and mode == HardwareMode.SUDO:  # one check: the summary's, and what is run
        facts = vendor.collector_facts(mode, platform, full_sudo)
        (raw_dir.parent / COLLECTOR_FILE).write_text(json.dumps(facts, indent=1))
        if "refused" in facts:
            raise PermissionError(facts["refused"])
        raised = facts["collector"]
    collector = vendor.collector_command(
        mode, trace_only, os.environ, raw_dir, platform, devices, full_sudo, raised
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
    """Whether `mode` works on this machine right now, and if not, why (UI 3.4). The sudo
    mode is not, once a raised run here has failed its checks (`turn_sudo_off`)."""
    if mode == HardwareMode.SUDO and (off := sudo_off()) is not None:
        return False, sudo_off_text(off)
    return vendor_of(platform).available(mode, platform, full_sudo)


# Where root's files are looked for after a raised run, and how deep (review 24): the
# temporary directories every user can write, with the trees collectors keep in them.
SCANNED = (("/tmp", 4), ("/var/tmp", 3))
SCAN_LIMIT = 200_000  # entries per scan, at most: past that, the scan says it stopped
SCAN_STOPPED = "(the scan stopped)"


def root_entries(skip: Path, scanned=SCANNED, owner: int = 0) -> dict[str, tuple]:
    """Every entry `owner` (root) owns under the scanned directories, to the depth given,
    `skip` and what is under it left out (the run's own directory): path -> (inode, is a
    directory, mtime in ns). Links are not followed; a directory this user may not list is
    passed by (what is in it is not seen: a lower bound). Contents are never read."""
    skip_real = os.path.realpath(skip)
    found: dict[str, tuple] = {}
    seen = 0
    for top, depth in scanned:
        todo = [(os.path.realpath(top), 0)]
        while todo:
            here, level = todo.pop()
            try:
                entries = list(os.scandir(here))
            except OSError:
                continue
            for entry in entries:
                seen += 1
                if seen > SCAN_LIMIT:
                    found[SCAN_STOPPED] = (seen, False, 0)
                    return found
                path = entry.path
                if path == skip_real or path.startswith(skip_real + os.sep):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                is_dir = stat.S_ISDIR(st.st_mode)
                if st.st_uid == owner:
                    found[path] = (st.st_ino, is_dir, st.st_mtime_ns)
                if is_dir and level + 1 < depth:
                    todo.append((path, level + 1))
    return found


def new_root_entries(before: dict[str, tuple], after: dict[str, tuple]) -> list[dict]:
    """Root's entries that are new since `before` (a path not there, or another inode), and
    root's files changed since: path, kind and what `lstat` shows; never their contents. A
    directory that was there and only got new entries is not listed: they are."""
    found = []
    if SCAN_STOPPED in after or SCAN_STOPPED in before:
        what = f"the search for root's new files stopped after {SCAN_LIMIT} entries"
        found.append({"what": what})
    for path, (ino, is_dir, mtime) in sorted(after.items()):
        if path == SCAN_STOPPED:
            continue
        then = before.get(path)
        new = then is None or then[0] != ino
        if new or (not is_dir and then[2] != mtime):
            try:
                facts = file_facts(os.lstat(path))
            except OSError:
                facts = {}
            kind = "directory" if is_dir else "file"
            found.append(
                {
                    "what": f"{path}: root's {kind}, {'new' if new else 'changed'} since the run "
                    "started (not necessarily this run's)",
                    "path": path,
                    "root_must_remove": True,
                }
                | facts
            )
    return found


def after_raised(
    platform: Platform, out_dir: Path, before: dict[str, tuple], skip: Path
) -> list[dict]:
    """The checks after a run with a raised collector (review 24), as findings (empty: none):
    the run's raw directory and the collector's temporary directory in it are still the
    caller's own directories, not links; what the collector printed says it wrote only in
    the raw directory (when it was started: the launcher wrote launch.json just before);
    and nothing of root's is new under /tmp or /var/tmp (`root_entries`, taken before, both
    leaving out `skip`: the call's working directory)."""
    raw_dir = out_dir / RAW_DIR
    vendor = vendor_of(platform)
    found: list[dict] = []
    for d in (raw_dir, raw_dir / vendor.raised_temp):
        try:
            st = d.lstat()
        except OSError:
            continue  # the launcher did not get as far as making it
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            what = f"{d} is not the caller's directory any more (a link, or another owner's)"
            found.append({"what": what, "path": str(d)} | file_facts(st))
    launched = raw_dir / LAUNCH_FILE
    if launched.is_file():
        collector = json.loads(launched.read_text()).get("collector", [])
        outputs = [a.removeprefix("--output=") for a in collector if a.startswith("--output=")]
        log = out_dir / "run.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        found += vendor.raised_output(text, raw_dir, outputs[0] if outputs else "")
    found += new_root_entries(before, root_entries(skip))
    return found


def remove_raw(out_dir: Path) -> list[dict]:
    """Delete the run's raw directory; what is left of it (root's, which the caller could
    not remove), as findings."""
    raw_dir = out_dir / RAW_DIR
    shutil.rmtree(raw_dir, ignore_errors=True)
    if not os.path.lexists(raw_dir):
        return []
    left = [raw_dir, *raw_dir.rglob("*")] if raw_dir.is_dir() else [raw_dir]
    found = []
    for p in left:
        try:
            facts = file_facts(p.lstat())
        except OSError:
            continue
        what = f"{p} is left in the run's directory: the caller could not remove it"
        found.append({"what": what, "path": str(p), "root_must_remove": True} | facts)
    return found


def sudo_off_mark() -> Path:
    """The file that turns the sudo mode off on this machine: in the caller's own cache
    directory (XDG_CACHE_HOME, else ~/.cache), per host name (a home may be shared by
    several machines)."""
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "weaveprof" / f"sudo-off-{socket.gethostname()}.json"


def sudo_off() -> dict | None:
    """What the mark says, when there is one (a mark that cannot be read still counts)."""
    mark = sudo_off_mark()
    if not os.path.lexists(mark):
        return None
    try:
        return json.loads(mark.read_text()) | {"mark": str(mark)}
    except (OSError, ValueError):
        return {"mark": str(mark), "since": "?", "why": ["the mark could not be read"]}


def sudo_off_text(off: dict) -> str:
    remove = off.get("root_must_remove") or []
    return (
        f"the sudo mode is off on this machine since {off.get('since')}: a raised run failed "
        f"its checks ({'; '.join(off.get('why', []))})"
        + (f"; someone with root must remove {remove}" if remove else "")
        + f". Once a person has seen to that, delete {off['mark']} to turn it back on"
    )


def turn_sudo_off(findings: Sequence[dict]) -> Path:
    """Write the mark (0600, in a 0700 directory) with what failed: paths, owners and modes
    only. Returns where it is."""
    mark = sudo_off_mark()
    mark.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    mark.parent.chmod(0o700)
    text = json.dumps(
        {
            "since": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "host": socket.gethostname(),
            "why": [f["what"] for f in findings],
            "root_must_remove": [f["path"] for f in findings if f.get("root_must_remove")],
            "to_turn_back_on": "delete this file, once a person has seen to the above",
        },
        indent=1,
    )
    handle = os.open(mark, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w") as f:
        f.write(text)
    return mark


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
