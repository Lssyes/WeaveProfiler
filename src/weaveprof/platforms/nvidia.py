"""The NVIDIA vendor module.

Responsible for: collecting with `nsys` (trace only, direct, or with the
collector alone elevated), reading kernel windows and GPU metrics from its
export, and deleting the raw collection afterwards (Spec 4.1 item 4); reading
compiled kernels with `cuobjdump`: registers, static shared memory, instruction
counts and the probes' tags (Spec 4.4 structure and occupancy).
Not responsible for: deciding whether to elevate (the caller passes the
mode), or choosing GPUs: it reads them from the environment of the run.

Done so far: the CUDA trace without hardware counters and without elevation
(the `off` mode, and `trace_only`): kernel start and end times of every
process of the run, limited to the call the helper marks with
cuProfilerStart and cuProfilerStop. Hardware counters (`direct`, `sudo`)
come with PR 14. Reading compiled kernels with `cuobjdump` is done too.
"""

import re
import shutil
import sqlite3
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from weaveprof.formats.records import TAG_CLOSE, TAG_OPEN
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import CaptureData, Instance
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
    tags; a store whose tag register was last written by anything else is left out."""
    tags = set()
    for i, text in enumerate(body):
        anchor = None if (store := _PROBE_STORE.match(text)) else _ANCHOR_STORE.match(text)
        if not (store or anchor):
            continue
        store = store or anchor
        register = f"R{int(store.group(1)) + 2}"
        literal = re.compile(
            rf"^(?:IMAD\.MOV\.U32|MOV32I|MOV)\s+{register},\s*(?:RZ,\s*RZ,\s*)?(-?0x[0-9a-f]+)$"
        )
        for before in reversed(body[max(0, i - _LOOKBACK) : i]):
            if m := literal.match(before):
                tag = int(m.group(1), 16) & 0xFFFF_FFFF
                if not anchor or tag in _ANCHOR_TAGS:
                    tags.add(tag)
                break
            operands = before.split(None, 1)
            if (
                len(operands) == 2
                and not before.startswith("ST")
                and operands[1].startswith(f"{register},")
            ):
                break  # written by something else
    return frozenset(tags)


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
