"""The NVIDIA vendor module.

Responsible for: collecting with `nsys` (trace only, direct, or with the
collector alone elevated), reading kernel windows and GPU metrics from its
export, and deleting the raw collection afterwards (Spec 4.1 item 4); reading
compiled kernels with `cuobjdump`: registers, static shared memory, instruction
counts and the probes' tags (Spec 4.4 structure and occupancy).
Not responsible for: deciding whether to elevate (the caller passes the
mode), or choosing GPUs: it reads them from the environment of the run.

The CUDA trace (kernel start and end times of every process of the run,
limited to the calls the helper marks with cuProfilerStart and cuProfilerStop)
and, when asked for, the GPU metrics of the devices the run uses, sampled by
`nsys --gpu-metrics-*` (PR 14). Without elevation (`direct`) as the caller;
with `sudo`, only `nsys` itself is raised: `sudo -n TMPDIR=<raw>/tmp <nsys> profile
--run-as=<caller> ...`, so that `nsys` starts the program as the caller and keeps
its temporary files (the raw collection while it runs, and a report it could not
put at --output) in the run's private directory (review 24). Nothing else is ever
run under sudo; the `nsys` it runs is the one the device description names, and
the caller must not be able to change it or anything it loads (`_trust`). What
nsys prints says where it wrote (`raised_output`): anything outside the run's
directory is a failure. Reading compiled kernels with `cuobjdump` is done too.
"""

import os
import pwd
import re
import secrets
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats.records import TAG_CLOCK, TAG_CLOSE, TAG_OPEN
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData, HardwareData, Instance
from weaveprof.platforms.base import Platform, file_facts

REPORT = "collect"  # the collector's file in the raw directory: collect.nsys-rep, collect.sqlite
# A raised nsys's TMPDIR, inside the raw directory (0700, made by the caller before sudo):
# sudo clears the caller's TMPDIR, so it is given on sudo's command line (review 24).
SUDO_TMP = "tmp"
# Made by the caller inside SUDO_TMP before sudo, 0700, no sticky bit: the directories a raised
# nsys keeps its session in. If it uses them as they are, what root leaves in them the caller,
# their owner, can remove (V1: root made them itself, and the caller could not; review 24,
# second recheck).
SUDO_PRECREATED = ("nvidia", "nvidia/nsight_systems", "nvidia/nsight_systems/telemetry-0")
# The tree nsys shares between all its runs on a machine, whoever runs them: a raised nsys given
# its own TMPDIR does not touch it (V1); it is watched while a raised run lasts, and root's new
# entries there are noted.
SHARED_TREE = "/tmp/nvidia"
# sudo by its absolute path, never through PATH: the launcher runs inside the run, with run.json's
# PATH, and gcc-toolset's PATH holds a bash `sudo` that empties every argument with a quote and
# runs `env ... scl enable ...` as root (S3 of PR 14c on H20). Must be root's and setuid.
SUDO = "/usr/bin/sudo"
# The sudo mode needs the caller to have full password-free sudo (review 24): only there is
# root writing temporary files into a directory the caller (the program) may write no
# step up. Elsewhere it is not offered.
NEEDS_FULL_SUDO = (
    "the sudo mode is offered only where the caller may run any command as root with sudo "
    "without a password (review 24); the caller's sudo rules here are narrower"
)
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
    raised_temp = SUDO_TMP  # the raised collector's TMPDIR, inside the run's raw directory
    raised_precreated = SUDO_PRECREATED
    raised_shared_tree = SHARED_TREE
    # What nsys tells its injection to use as temporary directory: noted by the program's first
    # step (capture._enter); said when it is not the run's own.
    agent_temp_variable = "NSYS_AGENT_TMP_DIR"
    # What nsys sets in the environment of the program it starts (its injection): kept when
    # the program's own environment is put back after a raised nsys (capture.launch).
    # A name ending in "_" is a prefix; any other, the whole name (review 23: listed, fixed).
    collector_variables = (
        "LD_PRELOAD",
        "CUDA_INJECTION64_PATH",
        "NSYS_",
        "CUPTI_",
        "QUADD_",
        "TRACE_START_IMMEDIATELY",
    )

    def collector_command(
        self,
        mode: HardwareMode,
        trace_only: bool,
        env: Mapping[str, str],
        raw_dir: Path,
        platform: Platform,
        devices: Sequence[tuple[int, str]] = (),
        full_sudo: bool = False,
        collector: str | None = None,
    ) -> list[str]:
        """The collector's command. With sudo, `collector` is the nsys the launcher's one
        check found (`collector_facts`, kept for the summary); without it, checked here.
        The raised nsys's temporary directory is made here, the caller's, 0700."""
        command = [_nsys(), "profile"]
        if mode != HardwareMode.OFF and not trace_only:
            if mode == HardwareMode.SUDO:
                if not full_sudo:
                    raise PermissionError(NEEDS_FULL_SUDO)
                nsys = collector or _trusted_nsys(platform, full_sudo)[0]  # refuses if in reach
                temp = raw_dir / SUDO_TMP
                temp.mkdir(mode=0o700)  # a new one: not there before, whatever the umask
                temp.chmod(0o700)
                for made in SUDO_PRECREATED:
                    (temp / made).mkdir(mode=0o700)
                    (temp / made).chmod(0o700)
                # On sudo's command line, not --preserve-env: sudo is setuid, and the dynamic
                # loader drops TMPDIR from its environment before sudo sees it (review 24).
                # A rule for ALL implies SETENV, which the sudo mode requires (full sudo).
                command = [SUDO, "-n", f"TMPDIR={temp}", nsys, "profile", f"--run-as={_user()}"]
            command += [
                f"--gpu-metrics-devices={','.join(str(index) for index, _ in devices)}",
                f"--gpu-metrics-set={platform.metric_set}",
                f"--gpu-metrics-frequency={platform.metric_frequency_hz}",
            ]
        return [
            *command,
            "--trace=cuda",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",  # only the call the helper marks
            "--capture-range-end=stop",
            # A new name each time and no overwriting: a raised collector writes into a
            # directory the program (the caller) can write too, and must not follow a
            # link the program put on a name it could guess (review 23).
            f"--output={raw_dir / f'{REPORT}-{secrets.token_hex(8)}'}",
        ]

    def hardware_devices(self, env: Mapping[str, str]) -> list[tuple[int, str]]:
        """The devices the run sees, as (physical index, UUID): what --gpu-metrics-devices
        takes, from the visible-devices variable the lock set (indices or UUIDs). sudo
        clears that variable, so the indices are worked out here, as the caller. A token of
        digits is an index only: on H20, GPU 6's UUID starts with 3 (S3 of PR 14b)."""
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        every = [
            (int(i), u.strip())
            for i, u in (row.split(",") for row in listed.splitlines() if row.strip())
        ]
        visible = env.get(self.devices_variable)
        if visible is None:
            return every
        found = []
        for token in (t.strip() for t in visible.split(",") if t.strip()):
            if token.isdigit():
                match = [d for d in every if d[0] == int(token)]
            else:
                match = [d for d in every if _uuid(d[1]).startswith(_uuid(token))]
            if len(match) != 1:
                raise ValueError(
                    f"{self.devices_variable} names {token!r}: not one GPU of this machine"
                )
            found.append(match[0])
        return found

    def read(
        self,
        raw_dir: Path,
        platform: Platform,
        visible_devices: str | None,
        devices: Sequence[tuple[int, str]] = (),
    ) -> CaptureData:
        reports = sorted(raw_dir.glob(f"{REPORT}*.nsys-rep"))
        exports = sorted(raw_dir.glob(f"{REPORT}*.sqlite"))
        if len(reports) > 1 or len(exports) > 1:
            raise ValueError(f"more than one collection in {raw_dir}")
        database = exports[0] if exports else raw_dir / f"{REPORT}.sqlite"
        if not exports:
            database = reports[0].with_suffix(".sqlite") if reports else database
            subprocess.run(
                [
                    _nsys(),
                    "export",
                    "--type=sqlite",
                    f"--output={database}",
                    str(database.with_suffix(".nsys-rep")),
                ],
                check=True,
                capture_output=True,
                # As the caller too, nsys keeps its temporary files in the run's directory.
                env={**os.environ, "TMPDIR": str(raw_dir)},
            )
        kernels, names, mangled = _kernels(database)
        hardware = _hardware(database, platform, devices) if devices else None
        return CaptureData("nsys cuda trace", visible_devices, kernels, names, mangled, hardware)

    def full_sudo(self) -> bool:
        return _full_sudo()

    def raised_output(self, log: str, raw_dir: Path, output: str) -> list[dict[str, Any]]:
        return raised_output(log, raw_dir, output)

    def available(
        self, mode: HardwareMode, platform: Platform, full_sudo: bool = False
    ) -> tuple[bool, str]:
        if mode == HardwareMode.SUDO:
            if why := _no_sudo():
                return False, why
            if not full_sudo:
                return False, NEEDS_FULL_SUDO
            try:
                trusted, not_root, _, _ = _trusted_nsys(platform, full_sudo)
            except (PermissionError, FileNotFoundError) as error:
                return False, str(error)
            # Not `sudo -n -l` here: the pipeline asked it once already (`full_sudo`). If sudo
            # then refuses (a password, a rule), run 6 fails, is run again with the trace
            # only, and the call says so (code 2).
            return True, f"{trusted}" + (f"; not root's: {not_root}" if not_root else "")
        found = shutil.which("nsys")
        if not found:
            return False, "nsys is not on PATH"
        if mode == HardwareMode.OFF:
            return True, f"nsys at {found}"
        if mode == HardwareMode.DIRECT:
            with tempfile.TemporaryDirectory(prefix="weaveprof-") as temp:  # not /tmp/nvidia
                listed = subprocess.run(
                    [found, "profile", "--gpu-metrics-devices=help"],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "TMPDIR": temp},
                )
            if "Insufficient privilege" in listed.stdout + listed.stderr:
                return False, (
                    "this user may not read the GPU performance counters (ERR_NVGPUCTRPERM): "
                    "the driver keeps them for administrators"
                )
            return True, f"nsys at {found} can sample GPU metrics as this user"
        return False, f"unknown hardware mode {mode}"

    def protected_by_sudo(self, platform: Platform, full_sudo: bool) -> dict[str, Any]:
        return protected_by_sudo(platform, full_sudo)

    def collector_facts(
        self, mode: HardwareMode, platform: Platform, full_sudo: bool = False
    ) -> dict[str, Any]:
        """For summary.json's env.hardware: which collector, and for sudo the places on its
        way that root does not own (user's decision 29: said, not hidden). For sudo this is
        the one check of the call's raised run: the launcher keeps it (COLLECTOR_FILE) and
        starts the nsys it names (review 23, third recheck)."""
        if mode == HardwareMode.SUDO:
            try:
                path, not_root, waived, full = _trusted_nsys(platform, full_sudo)
            except (PermissionError, FileNotFoundError) as error:
                return {"collector": platform.sudo_collector, "refused": str(error)}
            alone = _only_login_user(os.getuid())
            facts = {
                "collector": path,
                "full_sudo": full,
                "only_login_user": alone,
                "not_root_owned": not_root,
            }
            if waived:
                facts["path_checks_not_enforced"] = waived
            facts["note"] = FULL_SUDO_NOTE
            return facts
        return {"collector": shutil.which("nsys")}

    def read_binaries(self, files: Sequence[Path]) -> tuple[Instance, ...]:
        """Each function in each file's SASS (`cuobjdump -sass`), with its registers
        and static shared memory (`cuobjdump -res-usage`)."""
        found = []
        for file in files:
            sass = _cuobjdump("-sass", file)
            if sass is None:
                continue
            resources = _resources(_cuobjdump("-res-usage", file) or "")
            for arch, name, body in _functions(sass):
                key = (arch, name) if (arch, name) in resources else (None, name)
                if key not in resources:
                    raise ValueError(f"{file}: cuobjdump -res-usage does not list {name}")
                registers, shared = resources[key]
                mnemonics = Counter(text.split()[0].split(".")[0] for text in body)
                found.append(
                    Instance(file, name, arch, registers, shared, dict(mnemonics), _tags(body))
                )
        return tuple(found)


# A probe of the CUDA C++ recorder is one 16-byte store that evicts first
# (`st.global.cs.v4`); its third register holds the tag, put there from a
# literal a few instructions before (H20: 3 to 5).
_PROBE_STORE = re.compile(r"^STG\.E\.EF\.128\s.*,\s*R(\d+)$")
# The recorder's anchors are plain 16-byte stores (ST.E.128, generic address): from
# those only the anchors' own tags are kept, so that the user's stores add nothing.
_ANCHOR_STORE = re.compile(r"^ST\.E\.128\s.*,\s*R(\d+)$")
_ANCHOR_TAGS = (TAG_OPEN, TAG_CLOSE)
_PAIR_GAP = 4  # instructions from an anchor's store to its clock record's, at most
_LOOKBACK = 32  # instructions searched back from a probe's store for its tag
_INSTRUCTION = re.compile(r"^\s*/\*[0-9a-f]{4,}\*/\s*(.*?)\s*;\s*(?:/\*[^*]*\*/)?\s*$")
_PREDICATE = re.compile(r"^@!?U?P\w+\s+")
_FUNCTION = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
_ARCH = re.compile(r"(?:\barch = |\bcode for )(sm_\w+)")
_USAGE = re.compile(r"\bREG:(\d+)\b.*\bSHARED:(\d+)\b")


def _cuobjdump(option: str, file: Path) -> str | None:
    """Its output; None for a file with no device code."""
    done = subprocess.run(["cuobjdump", option, str(file)], capture_output=True, text=True)
    if done.returncode and "does not contain device code" in done.stderr:
        return None
    if done.returncode:
        raise RuntimeError(f"cuobjdump {option} {file} failed: {done.stderr.strip()[-500:]}")
    return done.stdout


def _functions(sass: str) -> list[tuple[str | None, str, list[str]]]:
    """(arch, name, instructions without addresses, encodings or predicates) per function."""
    found: list[tuple[str | None, str, list[str]]] = []
    arch = None
    for line in sass.splitlines():
        if m := _ARCH.search(line):
            arch = m.group(1)
        elif m := _FUNCTION.match(line):
            found.append((arch, m.group(1), []))
        elif found and (m := _INSTRUCTION.match(line)):
            found[-1][2].append(_PREDICATE.sub("", m.group(1)))
    return found


def _resources(text: str) -> dict[tuple[str | None, str], tuple[int, int]]:
    """(registers, static shared bytes) per (arch, function); arch is None when the
    output names none (a file with code for one architecture)."""
    found, arch, name = {}, None, None
    for line in text.splitlines():
        if m := _ARCH.search(line):
            arch = m.group(1)
        elif line.strip().startswith("Function "):
            name = line.strip().removeprefix("Function ").rstrip(":").strip()
        elif name and (m := _USAGE.search(line)):
            found[(arch, name)] = (int(m.group(1)), int(m.group(2)))
            name = None
    return found


def _tags(body: list[str]) -> frozenset[int]:
    """The literal each probe store writes as its tag, and the entry and exit anchors'
    tags; a store whose tag register was last written by anything else is left out.

    An anchor is two plain stores, the second the clock record's (TAG_CLOCK): only
    the pair counts, since a lone plain store of 0x40000000 is just as likely a
    user's 2.0f (review 20)."""
    tags = set()
    plain: list[tuple[int, int | None]] = []  # (index, tag) of each plain 16-byte store
    for i, text in enumerate(body):
        if store := _PROBE_STORE.match(text):
            tag = _literal(body, i, f"R{int(store.group(1)) + 2}")
            if tag is not None:
                tags.add(tag)
        elif store := _ANCHOR_STORE.match(text):
            plain.append((i, _literal(body, i, f"R{int(store.group(1)) + 2}")))
    for (i, tag), (j, then) in zip(plain, plain[1:], strict=False):
        if tag in _ANCHOR_TAGS and then == TAG_CLOCK and j - i <= _PAIR_GAP:
            tags.add(tag)
    return frozenset(tags)


def _literal(body: list[str], end: int, register: str, depth: int = 0) -> int | None:
    """The literal last put in `register` before instruction `end`, also through one copy
    from a uniform register (`MOV Rk, URj` after `UMOV URj, literal`); None if it was
    last written by anything else, or not within the lookback."""
    put = re.compile(
        rf"^(?:IMAD\.MOV\.U32|MOV32I|MOV|UMOV)\s+{register},\s*(?:RZ,\s*RZ,\s*)?(-?0x[0-9a-f]+)$"
    )
    copied = re.compile(
        rf"^(?:IMAD\.MOV\.U32|IMAD\.U32|MOV)\s+{register},\s*(?:RZ,\s*RZ,\s*)?(UR\d+)$"
    )
    for k in range(end - 1, max(-1, end - 1 - _LOOKBACK), -1):
        before = body[k]
        if m := put.match(before):
            return int(m.group(1), 16) & 0xFFFF_FFFF
        if (m := copied.match(before)) and depth == 0:
            return _literal(body, k, m.group(1), depth + 1)
        operands = before.split(None, 1)
        if (
            len(operands) == 2
            and not before.startswith("ST")
            and operands[1].startswith(f"{register},")
        ):
            return None  # written by something else
    return None


def _trusted_nsys(platform: Platform, full_sudo: bool) -> tuple[str, list[str], list[str], bool]:
    """The nsys sudo may run: the one the device description names (never the first on
    PATH: H20's CUDA toolkit has its own), when nothing it is or loads can be changed by
    anyone but the caller (`_Trust`; user's decisions 29 and 30, review 23 recheck).

    Only where the caller may run any command as root with sudo, without a password
    (`full_sudo`, asked once per call by the pipeline: `_full_sudo`; review 24): elsewhere
    the sudo mode is refused. There, what the caller itself could change (its own files,
    what it or its groups may write) is recorded, not refused: the program runs as the
    caller and could do more with sudo itself (user's decision 30). What any user could
    change is refused, unless the caller is the machine's only login user.

    The raised nsys's temporary directory is not /tmp/nvidia any more but the run's own
    (SUDO_TMP, on sudo's command line), so that is not checked here; whatever root leaves
    under /tmp is found after the run (`capture.root_entries`). Returns the real path, the
    places root does not own, what was recorded instead of refused, and full sudo."""
    if not platform.sudo_collector:
        raise FileNotFoundError(f"the description of {platform.name} names no collector for sudo")
    if not full_sudo:
        raise PermissionError(NEEDS_FULL_SUDO)
    given = Path(platform.sudo_collector)
    if not given.is_file():
        raise FileNotFoundError(f"{given} is not there")
    uid = os.getuid()
    alone = _only_login_user(uid)
    trust = _Trust(uid, _caller_groups(uid), lenient=True, lenient_others=alone)
    real = trust.collector(given)
    return str(real), sorted(trust.not_root.values()), trust.waived, True


# Read under sudo where the caller cannot read them (root's 0600 on every Linux): these two
# names, fixed, nothing set (no "="); review 24, fourth recheck.
PROTECTED_NAMES = ("fs.protected_symlinks", "fs.protected_regular")


def protected_by_sudo(platform: Platform, full_sudo: bool) -> dict[str, Any]:
    """The two values, read once with `sudo -n <sysctl> -n <the two names>`: the sysctl the
    description names (`sudo_sysctl`), its real path, checked as the collector's is (`_Trust`:
    nothing on its way any user but the caller could change). Only with full sudo. Returns
    {name: int or None, "read_by": how, and "why" when not read}."""
    found: dict[str, Any] = {n.split(".")[1]: None for n in PROTECTED_NAMES}
    if not full_sudo:
        return found | {"read_by": None, "why": NEEDS_FULL_SUDO}
    if not platform.sudo_sysctl:
        return found | {"read_by": None, "why": f"{platform.name}'s description names no sysctl"}
    try:
        real, not_root, waived = _trusted_reader(Path(platform.sudo_sysctl))
    except (PermissionError, FileNotFoundError) as error:
        return found | {"read_by": None, "why": str(error)}
    command = [SUDO, "-n", real, "-n", *PROTECTED_NAMES]
    assert not any("=" in a for a in command[3:])  # read only
    code, out, err = _sudo_sysctl(command)
    values = out.split()
    how = {"read_by": f"sudo -n {real} -n", "sysctl_not_root_owned": not_root}
    if waived:
        how["sysctl_path_checks_not_enforced"] = waived
    if code or len(values) != 2 or not all(v.isdigit() for v in values):
        why = f"sudo -n {real} -n ... gave exit {code}, {len(values)} values: {err.strip()[:200]}"
        return found | how | {"why": why}
    return dict(zip(found, map(int, values), strict=True)) | how


def _sudo_sysctl(command: list[str]) -> tuple[int, str, str]:
    """The one read-only sudo besides the collector and the listing (tests stand it in)."""
    done = subprocess.run(command, capture_output=True, text=True)
    return done.returncode, done.stdout, done.stderr


def _trusted_reader(given: Path) -> tuple[str, list[str], list[str]]:
    """The real path of a program sudo is to run for reading, and the places on its way root
    does not own: each directory and link hop on the way and the file itself, as for the
    collector (full sudo: what only the caller could change is recorded; what anyone could
    change refused unless the caller logs in alone). Also returns what was recorded instead
    of refused. Its libraries are not checked: sudo loads the same system ones itself."""
    uid = os.getuid()
    trust = _Trust(uid, _caller_groups(uid), lenient=True, lenient_others=_only_login_user(uid))
    real = trust.resolve(given)
    if real is None or not real.is_file():
        raise FileNotFoundError(f"{given} does not lead to a file")
    trust.check(real, above=False)
    return str(real), sorted(trust.not_root.values()), trust.waived


def _full_sudo() -> bool:
    """Whether the caller may run any command as root with sudo without a password: one
    `sudo -n -l` (listing mode, runs nothing as root), read in memory for a rule whose
    command is ALL, tagged NOPASSWD, run as root or ALL. Its text is not kept, printed or
    returned: only the answer. A non-zero exit, or nothing that reads so: False."""
    if _no_sudo():
        return False
    code, listing = _sudo_listing()
    return code == 0 and _grants_everything(listing)


def _sudo_listing() -> tuple[int, str]:
    """`sudo -n -l`: the caller's rules, listed; nothing is run as root."""
    asked = subprocess.run([SUDO, "-n", "-l"], capture_output=True, text=True)
    return asked.returncode, asked.stdout


def _no_sudo() -> str | None:
    """Why SUDO is not the system's sudo (not there, not root's, not setuid), or None."""
    try:
        st = os.stat(SUDO)
    except OSError:
        return f"{SUDO} is not there"
    if st.st_uid != 0 or not st.st_mode & stat.S_ISUID:
        return f"{SUDO} is not root's setuid sudo (uid {st.st_uid}, mode {oct(st.st_mode)[-4:]})"
    return None


_RULE = re.compile(r"^\s*\((?P<runas>[^)]*)\)\s*(?P<rest>.*)$")


def _grants_everything(listing: str) -> bool:
    """A listed rule `(<runas>) [TAG: ...] <commands>` with NOPASSWD among its tags, ALL
    among its commands, and root or ALL among the users it runs as; not one tagged NOSETENV
    (the sudo mode gives TMPDIR on sudo's command line)."""
    for line in listing.splitlines():
        rule = _RULE.match(line)
        if not rule:
            continue
        users = rule["runas"].split(":")[0]
        if not {"ALL", "root"} & {u.strip() for u in users.split(",")}:
            continue
        rest, tags = rule["rest"], set()
        while (tag := re.match(r"^([A-Z_]+):\s*", rest)) is not None:
            tags.add(tag[1])
            rest = rest[tag.end() :]
        if "NOSETENV" in tags:  # TMPDIR could not be given on sudo's command line
            continue
        if "NOPASSWD" in tags and "ALL" in {c.strip() for c in rest.split(",")}:
            return True
    return False


FULL_SUDO_NOTE = (
    "the caller's sudo rules list one for any command, as root, tagged NOPASSWD (read from "
    "sudo -n -l). Under that rule the program, which runs as the caller, could use sudo "
    "itself, so the places on nsys's way that only the caller could change (its own files, "
    "what it or its groups may write) are recorded here, not refused (user's decision 30); "
    "places any user could change are refused, unless the caller is the machine's only "
    "login user. The raised nsys is given the run's private directory as TMPDIR (on sudo's "
    "command line); whether it kept to it is checked after the run (env.hardware."
    "checks_after_run; feedback.json when it did not). This assumes the program does not try "
    "on purpose to make nsys write elsewhere (review 24)"
)


def _only_login_user(uid: int) -> bool:
    """Whether no other account can log in here: /etc/passwd's users with uid >= 1000 and a
    shell that is not nologin or false, the caller aside. Names are not kept."""
    me = pwd.getpwuid(uid).pw_name
    try:
        lines = Path("/etc/passwd").read_text().splitlines()
    except OSError:
        return False
    for line in lines:
        f = line.split(":")
        if len(f) >= 7 and f[2].isdigit() and int(f[2]) >= 1000 and f[0] != me:
            if not f[6].rstrip().endswith(("nologin", "false")):
                return False
    return True


_GENERATING = re.compile(r"Generating '([^']+)'")
_FAILED = re.compile(r"Failed to create\b.*")


def raised_output(log: str, raw_dir: Path, output: str) -> list[dict[str, Any]]:
    """What a raised nsys's own words in the run's log say went wrong (review 24): every
    file it names where it puts the raw collection (`Generating '<path>'`) and every file
    under `Generated:` must be in the run's raw directory, the one generated must be
    exactly --output's report, and it must not say `Failed to create`. No `Generating` or
    no `Generated` line is a failure too: then nothing says where it wrote. Each finding:
    `what`, and for a file outside, `path` (and what `lstat` shows of it now)."""
    lines = [line.split("\r")[-1] for line in log.split("\n")]  # what a terminal shows
    found: list[dict[str, Any]] = []
    generating = [m[1] for line in lines if (m := _GENERATING.search(line))]
    generated: list[str] = []
    for i, line in enumerate(lines):
        if line.strip().startswith("Generated:"):
            rest = line.strip().removeprefix("Generated:").strip()
            generated += [rest] if rest else []
            for after in lines[i + 1 :]:
                if not after[:1].isspace() or not after.strip():
                    break
                generated.append(after.strip())
    for line in lines:
        if failed := _FAILED.search(line):
            found.append({"what": f"nsys says: {failed[0].strip()}"})
    if not generating:
        found.append({"what": "nsys did not say where it put the raw collection (no Generating)"})
    if not generated:
        found.append({"what": "nsys did not say it generated a report (no Generated line)"})
    for path in dict.fromkeys(generating + generated):
        if not _inside(path, raw_dir):
            found.append({"what": f"nsys wrote {path}, outside the run's directory"} | _now(path))
    expected = f"{output}.nsys-rep"
    if generated and [os.path.normpath(p) for p in generated] != [os.path.normpath(expected)]:
        found.append({"what": f"nsys generated {generated}, not {expected} alone"})
    return found


def _inside(path: str, top: Path) -> bool:
    return Path(os.path.normpath(path)).is_relative_to(os.path.normpath(top))


def _now(path: str) -> dict[str, Any]:
    """`path` as `lstat` shows it now: owner, mode, and who may read it by its bits."""
    try:
        st = os.lstat(path)
    except OSError:
        return {"path": path, "exists": False}
    return {"path": path, "exists": True} | file_facts(st)


class _Trust:
    """What a raised nsys runs, loads or writes into must be out of the caller's reach:
    not the caller's (it could make it writable again), not writable by the caller
    (`os.access`, so ACLs count too), not writable by anyone, not writable by a group of
    the caller's. Paths are followed component by component, as the kernel does: every
    directory passed and every link on the way (each hop) are checked; a link that leads
    nowhere is checked up to the nearest place that exists (the caller could create it).
    Directories above the installation may be sticky and writable by anyone (/tmp: no one
    can rename or remove an entry not theirs); inside it, nothing may. Places root does not
    own are allowed and kept in `not_root`, to be said."""

    def __init__(
        self,
        uid: int,
        groups: set[int],
        writable=None,
        lenient: bool = False,
        lenient_others: bool = False,
    ) -> None:
        self.uid, self.groups = uid, groups
        # With full sudo (user's decision 30), what the caller itself could change (its own,
        # what it or its groups may write) is recorded, not refused: the program, as the
        # caller, could do more with sudo. What anyone could change is recorded instead only
        # when the caller is the machine's only login user (supervisor's rule).
        self.lenient, self.lenient_others = lenient, lenient_others
        self.waived: list[str] = []
        # Whether the caller may write a place: the kernel's answer for this process (the
        # caller), ACLs included; tests that stand for another caller give their own.
        self.writable = writable or (lambda p: os.access(p, os.W_OK))
        self.install: Path | None = None
        self.not_root: dict[str, str] = {}
        self.seen: set[tuple[Path, bool]] = set()

    def collector(self, given: Path) -> Path:
        """Check the collector's file and everything on its way, then its installation."""
        real = self.resolve(given)
        if real is None or not real.is_file():
            raise FileNotFoundError(f"{given} does not lead to a file")
        self.install = _install_root(real)
        self.inside(self.install)
        return real

    def inside(self, top: Path) -> None:
        """`top` and everything under it, as places nothing may be writable; a link by
        where it leads, walked into when that is a directory outside the installation."""
        top = self.resolve(top) or top
        if not top.exists():
            return
        self.check(top, above=False)
        if not top.is_dir():
            return
        for root, dirs, files in os.walk(top):
            for name in dirs + files:
                p = Path(root) / name
                if p.is_symlink():
                    target = self.resolve(p)
                    if target is not None and target.exists():
                        self.check(target, above=False)
                        outside = self.install is None or not target.is_relative_to(self.install)
                        if target.is_dir() and outside and (target, True) not in self.seen:
                            self.seen.add((target, True))
                            self.inside(target)
                else:
                    self.check(p, above=False)

    def resolve(self, path: Path) -> Path | None:
        """Follow `path` from / one component at a time, checking each directory passed and
        each link's directory; the place it leads to (it may not exist), or None for a loop."""
        todo = list(Path(os.path.abspath(path)).parts[1:])
        current, hops = Path("/"), 0
        self.check(current, above=True)
        while todo:
            name = todo.pop(0)
            if name in ("", "."):
                continue
            if name == "..":
                current = current.parent
                continue
            following = current / name
            if not os.path.lexists(following):
                return Path(following, *todo)  # nothing further exists: checked up to here
            if following.is_symlink():
                hops += 1
                if hops > 40:
                    raise PermissionError(f"{path}: too many links on the way")
                target = Path(os.readlink(following))
                if target.is_absolute():
                    current = Path("/")
                todo = [*target.parts[1 if target.is_absolute() else 0 :], *todo]
                continue
            self.check(following, above=bool(todo))
            current = following
        return current

    def check(self, p: Path, above: bool) -> None:
        if (p, above) in self.seen:
            return
        self.seen.add((p, above))
        st = p.lstat()
        where = f"{p} uid={st.st_uid} gid={st.st_gid} mode={oct(st.st_mode & 0o7777)[2:]}"
        own, others = [], []  # what the caller could change; what anyone could
        if st.st_uid == self.uid:
            own.append("the caller owns it")
        sticky = stat.S_ISDIR(st.st_mode) and st.st_mode & stat.S_ISVTX
        excepted = above and sticky and not (self.install and p.is_relative_to(self.install))
        anyone = not excepted and bool(st.st_mode & 0o002)
        if anyone:
            others.append("anyone may write it")
        elif not excepted and self.writable(p):
            own.append("the caller may write it (bits or an ACL)")
        if st.st_mode & 0o020 and st.st_gid in self.groups:
            own.append("a group of the caller's may write it")
        if st.st_uid != 0:
            self.not_root[str(p)] = where
        refused = (own and not self.lenient) or (others and not self.lenient_others)
        if refused:
            raise PermissionError(f"{where}: {(others or own)[0]}; not run under sudo")
        if own or others:
            self.waived.append(f"{where}: {'; '.join(own + others)}")


def _trust(real: Path, uid: int, groups: set[int], writable=None, lenient=False) -> list[str]:
    """The checks of `_Trust` on a collector's file and its installation; the places root
    does not own (for tests and the summary)."""
    trust = _Trust(uid, groups, writable, lenient)
    trust.collector(real)
    return sorted(trust.not_root.values())


def _caller_groups(uid: int) -> set[int]:
    """The caller's groups: the system's list for its name (not $USER), with the groups the
    process carries (sg, newgrp may add some) and its real and effective gid."""
    found = set(os.getgroups()) | {os.getgid(), os.getegid()}
    if sys.platform.startswith("linux"):
        entry = pwd.getpwuid(uid)
        found |= set(os.getgrouplist(entry.pw_name, entry.pw_gid))
    return found


def _install_root(path: Path) -> Path:
    """The installation the real nsys file belongs to: the version's directory above its
    bin/, host-*/ or target-*/ directory (H20: .../nsight-systems/2026.1.3/ above
    target-linux-x64/nsys, S0), else the file's own directory."""
    here = path.parent
    if here.name == "bin" or here.name.startswith(("host-", "target-")):
        return here.parent
    return here


def _user() -> str:
    return pwd.getpwuid(os.getuid()).pw_name


def _uuid(text: str) -> str:
    """A GPU UUID as the helper reports it: no GPU- prefix, no dashes, lower case."""
    return text.strip().removeprefix("GPU-").replace("-", "").lower()


def _hardware(
    database: Path, platform: Platform, devices: Sequence[tuple[int, str]]
) -> HardwareData | None:
    """The GPU metrics of the export, as the device description's curves. A device's source
    (typeId) is one that holds every metric of a curve; its low byte is the device's index
    (H20, PR 14c: 4 devices gave typeIds ...01, ...03, ...04, ...05 with 30 metrics each,
    and ...101 ... ...105 with one metric, none of a curve). One device: its one such source."""
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"GPU_METRICS", "TARGET_INFO_GPU_METRICS"} <= tables:
            return None
        listed = db.execute(
            "SELECT DISTINCT typeId, metricId, metricName FROM TARGET_INFO_GPU_METRICS"
        ).fetchall()
        rows = db.execute(
            "SELECT typeId, timestamp, metricId, value FROM GPU_METRICS ORDER BY typeId, timestamp"
        ).fetchall()
    data = np.array(rows, dtype=float).reshape(-1, 4)
    held: dict[int, set[str]] = {}
    for type_id, _, name in listed:
        held.setdefault(int(type_id), set()).add(name)
    sources = sorted(
        t for t, names in held.items() if any(set(c.metrics) <= names for c in platform.curves)
    )
    if len(devices) == 1 and len(sources) == 1:
        by_device = {devices[0][0]: sources[0]}
    else:
        by_device = {t & 0xFF: t for t in sources}
        if len(by_device) != len(sources) or set(by_device) != {i for i, _ in devices}:
            raise ValueError(
                f"the GPU metrics' sources {[hex(t) for t in sources]} are not one per device "
                f"asked for, {[i for i, _ in devices]}"
            )
    ids = {name: int(metric) for _, metric, name in listed}
    have = {c.name for c in platform.curves if all(m in ids for m in c.metrics)}
    missing = tuple(c.name for c in platform.curves if c.name not in have)
    dtype = np.dtype([("time", "<i8")] + [(c.name, "<f8") for c in platform.curves])
    samples = {}
    for index, _ in devices:
        mine = data[data[:, 0] == by_device[index]]
        times = np.unique(mine[:, 1].astype(np.int64))
        table = np.zeros(len(times), dtype)
        table["time"] = times
        at = np.searchsorted(times, mine[:, 1].astype(np.int64))
        for curve in platform.curves:
            if curve.name not in have:
                table[curve.name] = np.nan
                continue
            total = np.zeros(len(times))
            for metric in curve.metrics:
                pick = mine[:, 2] == ids[metric]
                np.add.at(total, at[pick], mine[pick, 3])
            table[curve.name] = total * curve.scale
        samples[index] = table
    return HardwareData(
        f"nsys gpu metrics {platform.metric_set}, {platform.metric_frequency_hz} Hz",
        platform.metric_frequency_hz,
        samples,
        {index: _uuid(uuid) for index, uuid in devices},
        missing,
    )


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
