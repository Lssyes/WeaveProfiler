"""The helper the agent's run_once.py calls: `wp.run(call, outputs=...)` (UI 1.1).

Responsible for: what happens inside the tested process: calling `call` the
planned number of times with the device waited for and the time taken
around each, the record buffer at its fixed address, the collector's
markers around one call, saving outputs and records.
Not responsible for: starting the process, `wrap`, the collector (runner and
capture do that from outside); what the saved outputs and records mean
(checks, decode).

The engine writes what one run is to do into a JSON file and names it in the
environment variable WEAVEPROF_RUNONCE (the runner, PR 07, does that):

    calls          how many times to call `call`
    save_outputs   after which calls (counted from 1) to save the outputs
    record_call    after which call to save the record buffer; none: never
    mark_calls     [first, last]: the collector's markers go before call `first` and
                   after call `last` (the record run: one call; the timed runs: all
                   timed calls); none: no markers
    buffer_bytes   size of the record buffer; none for the original build.
                   It is cleared before every call: the recorder counts
                   launches from the last clear
    out_dir        where each process writes, in a directory of its own
    lib_dir        where the C core is compiled to on first use

Each process writes `process-<pid>/result.json`: the device it saw, how long
each call took, the files it saved, and the error if there was one.

The work is done by a small C library (wp_runonce.c) so that a C++ program
can call the same code later; this module is the thin Python layer over it.
It imports nothing but the standard library: it runs inside the user's
environment.
"""

import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

PLAN = "WEAVEPROF_RUNONCE"
_SOURCE = Path(__file__).with_name("wp_runonce.c")
# An output's name becomes part of a file name: letters, digits, _ - . only, not first a dot.
_OUTPUT_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
_ran = False  # wp.run runs once per process


class RunOnceError(RuntimeError):
    """Something the helper cannot do, said in a sentence for the agent."""


def run(call: Callable[[], None], outputs: Mapping[str, Any]) -> None:
    """Run `call` as the engine planned for this run.

    `call` launches the tested kernel and nothing else: no synchronisation,
    no timing, no GPU selection of its own, and the same result every time
    (UI 1.2). `outputs` maps a name to each device array `call` writes: a
    torch tensor, or anything with `__cuda_array_interface__`; contiguous.
    """
    global _ran
    if _ran:
        raise RunOnceError("wp.run was called a second time in this process; call it once")
    plan = _plan()
    bad = [name for name in outputs if not _OUTPUT_NAME.fullmatch(str(name))]
    if bad:
        raise RunOnceError(
            f"output names {bad} cannot be file names: use letters, digits, _ - and ., "
            "not starting with a dot"
        )
    _ran = True
    out = Path(plan["out_dir"]) / f"process-{os.getpid()}"
    out.mkdir(parents=True, exist_ok=True)
    # uid and euid: the engine checks the program was not run as anyone else (PR 14:
    # with the collector raised by sudo, the program must still be the caller).
    result: dict[str, Any] = {
        "pid": os.getpid(),
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "call_us": [],
        "outputs": {},
    }
    core = None
    try:
        core = _core(Path(plan["lib_dir"]))
        result["device"] = core.open()
        core.sync(
            "a CUDA error was already there when wp.run started: was the tested kernel "
            "launched outside `call`? (UI 1.2 rule 3)"
        )
        if plan.get("buffer_bytes"):
            core.map(plan["buffer_bytes"])
            result["buffer_at"] = hex(core.base())
        for number in range(1, plan["calls"] + 1):
            _one_call(call, outputs, plan, core, out, number, result)
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if core is not None:
                core.unmap()
        except RunOnceError as error:  # an earlier error, if any, is the one to report
            result.setdefault("error", f"{type(error).__name__}: {error}")
        (out / "result.json").write_text(json.dumps(result, indent=1))


def _one_call(call, outputs, plan, core, out: Path, number: int, result: dict) -> None:
    if plan.get("buffer_bytes"):
        core.zero()
    first, last = plan.get("mark_calls") or (None, None)
    core.sync(f"before call {number}")
    if number == first:
        core.mark(True)
    start = time.perf_counter_ns()
    call()
    core.sync(f"in call {number} (or did `call` switch to another GPU?)")
    took = time.perf_counter_ns() - start
    if number == last:
        core.mark(False)
    result["call_us"].append(round(took / 1e3, 1))
    if number in plan.get("save_outputs", ()):
        result["outputs"][str(number)] = _save_outputs(outputs, core, out, number)
    if number == plan.get("record_call"):
        data = core.read(plan["buffer_bytes"])
        (out / "records.bin").write_bytes(data)
        result["records"] = {"file": "records.bin", "after_call": number, "bytes": len(data)}


def _plan() -> dict:
    path = os.environ.get(PLAN)
    if not path:
        raise RunOnceError(
            "wp.run only runs inside a run the engine started. Do not run run_once.py "
            "directly: call profile, whose first pass runs it unchanged (UI 1.1)."
        )
    return json.loads(Path(path).read_text())


def _save_outputs(outputs: Mapping[str, Any], core, out: Path, number: int) -> dict:
    saved = {}
    for name, array in outputs.items():
        pointer, nbytes, dtype, shape = _describe(name, array)
        host = ctypes.create_string_buffer(nbytes)
        core.copy(host, pointer, nbytes)
        file = f"{name}.{number}.bin"
        (out / file).write_bytes(host.raw)
        saved[name] = {"file": file, "dtype": dtype, "shape": shape, "bytes": nbytes}
    return saved


def _describe(name: str, array: Any) -> tuple[int, int, str, list[int]]:
    """Where an output is on the device, how many bytes, its type and shape."""
    if hasattr(array, "data_ptr") and hasattr(array, "is_contiguous"):  # a torch tensor
        if getattr(array, "is_cuda", True) is False:
            raise RunOnceError(f"output {name!r} is not on the GPU")
        if not array.is_contiguous():
            raise RunOnceError(f"output {name!r} is not contiguous; pass a contiguous array")
        nbytes = array.element_size() * array.numel()
        return array.data_ptr(), nbytes, str(array.dtype), list(array.shape)
    interface = getattr(array, "__cuda_array_interface__", None)
    if interface is None:
        raise RunOnceError(
            f"output {name!r} is neither a torch tensor nor an array with __cuda_array_interface__"
        )
    if interface.get("strides") is not None:
        raise RunOnceError(f"output {name!r} is not contiguous; pass a contiguous array")
    itemsize = int(interface["typestr"][2:])
    nbytes = itemsize * math.prod(interface["shape"])
    return interface["data"][0], nbytes, interface["typestr"], list(interface["shape"])


class _Core:
    """The C core, with every failure turned into a RunOnceError."""

    def __init__(self, library: ctypes.CDLL) -> None:
        self.lib = library
        library.wp_error.restype = ctypes.c_char_p
        library.wp_base.restype = ctypes.c_ulonglong
        library.wp_map.argtypes = [ctypes.c_ulonglong]
        library.wp_read.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]
        library.wp_copy.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]

    def _check(self, code: int, context: str = "") -> None:
        if code != 0:
            what = self.lib.wp_error().decode(errors="replace")
            raise RunOnceError(f"{context}: {what}" if context else what)

    def open(self) -> dict:
        ordinal = ctypes.c_int()
        uuid, bus = ctypes.create_string_buffer(33), ctypes.create_string_buffer(32)
        self._check(self.lib.wp_open(ctypes.byref(ordinal), uuid, bus))
        return {
            "ordinal": ordinal.value,
            "uuid": uuid.value.decode(),
            "pci_bus": bus.value.decode(),
        }

    def sync(self, context: str) -> None:
        self._check(self.lib.wp_sync(), context)

    def base(self) -> int:
        return self.lib.wp_base()

    def map(self, nbytes: int) -> None:
        self._check(self.lib.wp_map(nbytes))

    def zero(self) -> None:
        self._check(self.lib.wp_zero())

    def mark(self, start: bool) -> None:
        self._check(self.lib.wp_mark(int(start)))

    def read(self, nbytes: int) -> bytes:
        host = ctypes.create_string_buffer(nbytes)
        self._check(self.lib.wp_read(host, 0, nbytes))
        return host.raw

    def copy(self, host, pointer: int, nbytes: int) -> None:
        self._check(self.lib.wp_copy(host, pointer, nbytes))

    def unmap(self) -> None:
        self._check(self.lib.wp_unmap())


def _core(lib_dir: Path) -> _Core:
    return _Core(ctypes.CDLL(str(build(lib_dir))))


def build(lib_dir: Path) -> Path:
    """The C core compiled into `lib_dir`, compiling it the first time.

    Named by the hash of its source, so a changed source is compiled again.
    Several processes may start at once: each compiles to a name of its own
    and renames it into place, so none sees half a file.
    """
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    target = lib_dir / f"libwp_runonce-{digest}.so"
    if target.exists():
        return target
    compiler = shutil.which(os.environ.get("CC", "cc")) or shutil.which("gcc")
    include = _cuda_include()
    if compiler is None or include is None:
        raise RunOnceError(
            "cannot compile the helper's C core: "
            + (
                "no C compiler (CC, cc or gcc) on PATH"
                if compiler is None
                else "cuda.h and cudaProfiler.h not found together"
            )
            + "; it needs a C compiler and the CUDA toolkit's headers (set CUDA_HOME)"
        )
    lib_dir.mkdir(parents=True, exist_ok=True)
    partial = lib_dir / f".{target.name}.{os.getpid()}"
    command = [compiler, "-O2", "-std=gnu99", "-shared", "-fPIC", f"-I{include}", str(_SOURCE)]
    done = subprocess.run(command + ["-o", str(partial), "-ldl"], capture_output=True, text=True)
    if done.returncode != 0:
        raise RunOnceError(f"cannot compile the helper's C core: {done.stderr.strip()[-2000:]}")
    os.replace(partial, target)
    return target


def _cuda_include() -> Path | None:
    """The CUDA toolkit's include directory, holding both headers the core
    needs: under CUDA_HOME, CUDA_PATH, next to nvcc on PATH, or
    /usr/local/cuda; in each, `include` or (a conda toolkit)
    `targets/x86_64-linux/include`."""
    nvcc = shutil.which("nvcc")
    roots = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    roots += [str(Path(nvcc).resolve().parent.parent) if nvcc else None, "/usr/local/cuda"]
    for root in filter(None, roots):
        for include in (
            Path(root) / "include",
            Path(root) / "targets" / "x86_64-linux" / "include",
        ):
            if (include / "cuda.h").is_file() and (include / "cudaProfiler.h").is_file():
                return include
    return None
