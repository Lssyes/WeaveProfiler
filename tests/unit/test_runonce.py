"""The run-once helper without a GPU: its order of work against a stand-in for
the C core, how it describes outputs, and how it fails. The C core runs on a
GPU machine (PR 06's description); here it is only built against stand-in
headers (tests/data/runonce) to see how it fails when the driver lacks a
function."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from weaveprof import runonce
from weaveprof.formats import records
from weaveprof.runonce import RunOnceError


class FakeCore:
    """Records what the helper asks of the C core, in order."""

    def __init__(self, fail_sync_at=None):
        self.done = []
        self.fail_sync_at = fail_sync_at

    def open(self):
        self.done.append("open")
        return {"ordinal": 0, "uuid": "ab" * 16, "pci_bus": "0000:18:00.0"}

    def sync(self, context):
        self.done.append("sync")
        if context == self.fail_sync_at:
            raise RunOnceError(f"{context}: the device reported an error")

    def base(self):
        return records.BASE

    def map(self, nbytes):
        self.done.append(f"map {nbytes}")

    def zero(self):
        self.done.append("zero")

    def mark(self, start):
        self.done.append("mark start" if start else "mark stop")

    def read(self, nbytes):
        self.done.append(f"read {nbytes}")
        return bytes(range(nbytes))

    def copy(self, host, pointer, nbytes):
        self.done.append(f"copy {pointer:#x} {nbytes}")
        host[:nbytes] = bytes([pointer & 0xFF]) * nbytes

    def unmap(self):
        self.done.append("unmap")


class Tensor:
    """What the helper reads from a torch tensor."""

    def __init__(self, pointer, shape, size=4, contiguous=True, dtype="torch.float32"):
        self.pointer, self.shape, self.size = pointer, shape, size
        self.contiguous, self.dtype, self.is_cuda = contiguous, dtype, True

    def data_ptr(self):
        return self.pointer

    def is_contiguous(self):
        return self.contiguous

    def element_size(self):
        return self.size

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


@pytest.fixture(autouse=True)
def one_run_per_test(monkeypatch):
    """wp.run runs once per process; each test is a process of its own here."""
    monkeypatch.setattr(runonce, "_ran", False)


@pytest.fixture
def planned(tmp_path, monkeypatch):
    """Write a plan, point the helper at it, and give it a fake core."""

    def make(core=None, **fields):
        plan = {"calls": 5, "out_dir": str(tmp_path / "out"), "lib_dir": str(tmp_path / "lib")}
        plan.update(fields)
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        monkeypatch.setenv(runonce.PLAN, str(tmp_path / "plan.json"))
        core = core or FakeCore()
        monkeypatch.setattr(runonce, "_core", lambda lib_dir: core)
        return core

    return make


def result_of(tmp_path):
    (directory,) = (tmp_path / "out").iterdir()
    return directory, json.loads((directory / "result.json").read_text())


def test_without_a_plan_it_says_to_call_profile(monkeypatch):
    monkeypatch.delenv(runonce.PLAN, raising=False)
    with pytest.raises(RunOnceError, match="call profile"):
        runonce.run(lambda: None, outputs={})


def test_the_original_build_calls_and_saves_without_a_buffer(planned, tmp_path):
    core = planned(save_outputs=[4, 5])
    calls = []
    runonce.run(lambda: calls.append(1), outputs={"C": Tensor(0x1234, [2, 3])})
    assert len(calls) == 5
    assert not any(step.startswith(("map", "zero", "mark", "read")) for step in core.done)
    directory, result = result_of(tmp_path)
    assert len(result["call_us"]) == 5 and sorted(result["outputs"]) == ["4", "5"]
    saved = result["outputs"]["4"]["C"]
    assert saved == {"file": "C.4.bin", "dtype": "torch.float32", "shape": [2, 3], "bytes": 24}
    assert (directory / "C.4.bin").read_bytes() == b"\x34" * 24
    assert result["device"]["uuid"] == "ab" * 16 and "error" not in result


def test_the_instrumented_build_clears_before_every_call_and_keeps_one(planned, tmp_path):
    """The recorder counts launches from the last clear: clear before each call.
    The markers go around the chosen call only, inside the waits."""
    core = planned(calls=5, buffer_bytes=64, record_call=4, mark_calls=[4, 4])
    runonce.run(lambda: core.done.append("call"), outputs={})
    assert core.done[:3] == ["open", "sync", "map 64"]
    fourth = core.done.index("mark start") - 2
    assert core.done[fourth : fourth + 7] == [
        "zero",
        "sync",
        "mark start",
        "call",
        "sync",
        "mark stop",
        "read 64",
    ]
    assert core.done.count("zero") == 5 and core.done.count("call") == 5
    assert core.done[-1] == "unmap"
    directory, result = result_of(tmp_path)
    assert (directory / "records.bin").read_bytes() == bytes(range(64))
    assert result["records"] == {"file": "records.bin", "after_call": 4, "bytes": 64}
    assert result["buffer_at"] == hex(records.BASE)


def test_the_markers_can_go_around_a_range_of_calls(planned):
    """The timed runs trace every timed call (UI 1.5, 1.7): one start before the first,
    one stop after the last, each inside the waits around its call."""
    core = planned(calls=5, mark_calls=[2, 4])
    runonce.run(lambda: core.done.append("call"), outputs={})
    steps = [s for s in core.done if s in ("call", "mark start", "mark stop")]
    assert steps == ["call", "mark start", "call", "call", "call", "mark stop", "call"]
    start, stop = core.done.index("mark start"), core.done.index("mark stop")
    assert core.done[start - 1] == "sync" and core.done[stop - 1] == "sync"


def test_an_error_left_before_wp_run_points_at_rule_3(planned, tmp_path):
    message = (
        "a CUDA error was already there when wp.run started: was the tested kernel "
        "launched outside `call`? (UI 1.2 rule 3)"
    )
    planned(FakeCore(fail_sync_at=message))
    with pytest.raises(RunOnceError, match="outside `call`"):
        runonce.run(lambda: None, outputs={})
    _, result = result_of(tmp_path)
    assert "outside `call`" in result["error"] and result["call_us"] == []


def test_a_failing_call_is_written_down_and_raised(planned, tmp_path):
    core = planned(buffer_bytes=64)

    def call():
        raise ValueError("kernel launch failed")

    with pytest.raises(ValueError):
        runonce.run(call, outputs={})
    _, result = result_of(tmp_path)
    assert result["error"] == "ValueError: kernel launch failed"
    assert core.done[-1] == "unmap"


def test_outputs_are_torch_tensors_or_cuda_arrays():
    class CudaArray:
        __cuda_array_interface__ = {"data": (0x99, False), "shape": (4, 5), "typestr": "<f2"}

    assert runonce._describe("x", CudaArray()) == (0x99, 40, "<f2", [4, 5])
    bf16 = Tensor(0x10, [8], size=2, dtype="torch.bfloat16")
    assert runonce._describe("y", bf16) == (0x10, 16, "torch.bfloat16", [8])


@pytest.mark.parametrize(
    ("array", "message"),
    [
        (Tensor(0x10, [8], contiguous=False), "not contiguous"),
        (
            type(
                "Strided",
                (),
                {
                    "__cuda_array_interface__": {
                        "data": (1, False),
                        "shape": (2, 2),
                        "typestr": "<f4",
                        "strides": (4, 8),
                    }
                },
            )(),
            "not contiguous",
        ),
        (object(), "neither a torch tensor"),
    ],
)
def test_outputs_it_cannot_save_are_refused_by_name(array, message):
    with pytest.raises(RunOnceError, match=message):
        runonce._describe("z", array)


def test_the_c_core_and_the_recorder_agree_on_the_address():
    source = runonce._SOURCE.read_text()
    (base,) = re.findall(r"^#define WP_BASE (0x[0-9a-fA-F]+)ULL", source, flags=re.MULTILINE)
    assert int(base, 16) == records.BASE


def test_compiling_without_a_compiler_says_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(runonce.shutil, "which", lambda name: None)
    with pytest.raises(RunOnceError, match="no C compiler"):
        runonce.build(tmp_path / "lib")
    assert not (tmp_path / "lib").exists()


@pytest.mark.parametrize("name", ["../C", "a/b", ".hidden", "", "C D", "x\\y"])
def test_an_output_name_that_cannot_be_a_file_name_is_refused(planned, tmp_path, name):
    core = planned()
    with pytest.raises(RunOnceError, match="cannot be file names"):
        runonce.run(lambda: None, outputs={name: Tensor(0x10, [1])})
    assert core.done == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("name", ["C", "y_out", "attn-0", "v1.2", "_x"])
def test_ordinary_output_names_are_file_names(planned, tmp_path, name):
    planned(calls=4, save_outputs=[4])
    runonce.run(lambda: None, outputs={name: Tensor(0x10, [1])})
    directory, result = result_of(tmp_path)
    assert (directory / f"{name}.4.bin").is_file() and result["outputs"]["4"][name]["file"]


def test_a_second_wp_run_in_one_process_is_refused(planned):
    planned(calls=1)
    runonce.run(lambda: None, outputs={})
    with pytest.raises(RunOnceError, match="second time"):
        runonce.run(lambda: None, outputs={})


def test_the_include_directory_needs_both_headers(tmp_path, monkeypatch):
    conda = tmp_path / "conda" / "targets" / "x86_64-linux" / "include"
    conda.mkdir(parents=True)
    (conda / "cuda.h").write_text("")
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "conda"))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setattr(runonce.shutil, "which", lambda name: None)
    monkeypatch.setattr(runonce, "Path", _NoDefault(runonce.Path))
    assert runonce._cuda_include() is None
    (conda / "cudaProfiler.h").write_text("")
    assert runonce._cuda_include() == conda


class _NoDefault:
    """Path, except that /usr/local/cuda does not exist: the test looks only at CUDA_HOME."""

    def __init__(self, path):
        self.path = path

    def __call__(self, *parts):
        if parts and str(parts[0]).startswith("/usr/local/cuda"):
            return self.path("/nonexistent-cuda")
        return self.path(*parts)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_a_driver_without_a_function_is_reported_not_a_crash(tmp_path):
    """The C core against stand-in headers and a fake libcuda.so.1 that lacks
    cuCtxGetCurrent: opening it twice reports the missing function both times.
    Before the fix the core called into the library it had just closed."""
    data = Path(__file__).parent.parent / "data" / "runonce"
    library = "-shared" if sys.platform != "darwin" else "-dynamiclib"
    subprocess.run(
        ["cc", library, "-fPIC", "-o", str(tmp_path / "libcuda.so.1"), str(data / "fake_driver.c")],
        check=True,
    )
    program = tmp_path / "try_open"
    subprocess.run(
        [
            "cc",
            "-std=gnu99",
            f"-I{data}",
            "-o",
            str(program),
            str(data / "try_open.c"),
            str(runonce._SOURCE),
        ]
        + (["-ldl"] if sys.platform != "darwin" else []),
        check=True,
    )
    env = os.environ | {"LD_LIBRARY_PATH": str(tmp_path), "DYLD_LIBRARY_PATH": str(tmp_path)}
    done = subprocess.run([str(program)], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("libcuda.so.1 has no cuCtxGetCurrent") == 2
    assert "cuGetErrorName" not in done.stderr
