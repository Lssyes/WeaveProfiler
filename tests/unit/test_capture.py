"""The launcher and the CUDA trace without a GPU: a fake nsys runs the program it is given."""

import json
import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from weaveprof import capture, runner
from weaveprof.formats.run import RunSpec
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import RunPlan
from weaveprof.platforms import load
from weaveprof.platforms.nvidia import Nvidia

H20 = load("h20")
# Stands in for nsys: writes its arguments down, skips its own options, runs the program.
FAKE_NSYS = """#!/bin/sh
printf '%s\\n' "$@" > "$(dirname "$0")/nsys_args.txt"
[ "$1" = export ] && exit 1  # an export that fails
for a in "$@"; do case "$a" in --output=*) out="${a#--output=}";; esac; done
env > "$out.nsys-rep"  # like nsys: the report holds environments
shift  # profile
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do shift; done
exec "$@"
"""


@pytest.fixture
def fake_nsys(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "nsys").write_text(FAKE_NSYS)
    (bin_dir / "nsys").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return bin_dir


def test_the_launcher_is_the_engines_python_in_isolated_mode():
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, Path("/tmp/run1"))
    assert prefix[:3] == [sys.executable, "-I", "-c"] and prefix[-1] == "--"
    assert type(H20).model_validate_json(prefix[prefix.index("--platform") + 1]) == H20
    # the raw collection is in the run's out_dir, where the search for secrets looks
    assert "--trace-only" in prefix and prefix[prefix.index("--raw") + 1] == "/tmp/run1/raw"


def test_the_launcher_reads_the_devices_inside_the_run_after_wrap(tmp_path, fake_nsys):
    """UI 1.4: a lock in `wrap` picks the cards; the launcher, started after it, sees them
    and starts the collector. A `weaveprof` on the program's PYTHONPATH (the helper's) does
    not shadow the engine."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    (source / "weaveprof").mkdir(parents=True)  # a decoy package where the program can see it
    (source / "weaveprof" / "__init__.py").write_text("raise ImportError('decoy')\n")
    inputs.mkdir()
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    out_dir = copy.parent / "r1"
    raw = out_dir / capture.RAW_DIR
    raw.mkdir(parents=True)
    raw.chmod(0o755)  # there already, readable by others: the launcher makes it the owner's only
    spec = RunSpec(
        run=["/bin/sh", "-c", 'echo "$CUDA_VISIBLE_DEVICES" > seen.txt'],
        wrap=["env", "CUDA_VISIBLE_DEVICES=2"],  # what a GPU lock does
        env={"PYTHONPATH": str(copy)},
    )
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, out_dir)
    out = runner.run(copy, spec, RunPlan(calls=1), prefix, {}, out_dir)
    assert out.exit_code == 0, out.log.read_text()
    seen = json.loads((raw / capture.LAUNCH_FILE).read_text())
    assert seen["visible_devices"] == "2" and (copy / "seen.txt").read_text().strip() == "2"
    assert stat.S_IMODE(raw.stat().st_mode) == 0o700
    args = (fake_nsys / "nsys_args.txt").read_text().split("\n")
    assert args[0] == "profile" and "--trace=cuda" in args
    assert "--capture-range=cudaProfilerApi" in args and f"--output={raw / 'collect'}" in args


def make_export(raw: Path) -> None:
    """The two tables of nsys's SQLite export the reader uses, with two processes."""
    raw.mkdir(parents=True)
    (raw / capture.LAUNCH_FILE).write_text(json.dumps({"visible_devices": "4,5"}))
    with sqlite3.connect(raw / "collect.sqlite") as db:
        db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL"
            " (globalPid INTEGER, deviceId INTEGER, start INTEGER, end INTEGER,"
            " mangledName INTEGER, demangledName INTEGER)"
        )
        names = [(7, "gemm"), (8, "_Z4gemmv"), (9, "reduce"), (10, "_Z6reducev")]
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", names)
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)",
            [((101 << 24) | 5, 0, 300, 900, 10, 9), ((100 << 24) | 5, 1, 100, 700, 8, 7)],
        )


def test_kernel_windows_are_read_and_the_raw_collection_deleted(tmp_path):
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    data = capture.read(H20, tmp_path)
    assert data.source == "nsys cuda trace" and data.visible_devices == "4,5"
    assert data.names == ("gemm", "reduce")  # in order of first start
    assert data.mangled == ("_Z4gemmv", "_Z6reducev")  # what a compiled file's symbols are
    assert data.kernels.tolist() == [(100, 1, 100, 700, 0), (101, 0, 300, 900, 1)]
    assert not raw.exists()


def test_the_raw_collection_is_deleted_also_when_reading_fails(tmp_path, fake_nsys):
    """Review-18: an export that fails must not leave the collector's report behind."""
    raw = tmp_path / capture.RAW_DIR
    raw.mkdir()
    (raw / capture.LAUNCH_FILE).write_text("{}")
    (raw / "collect.nsys-rep").write_bytes(b"not a report")
    with pytest.raises(subprocess.CalledProcessError):
        capture.read(H20, tmp_path)
    assert not raw.exists()


def test_each_traced_process_is_matched_to_its_card_by_process_id(tmp_path):
    """Review-18: the trace numbers devices as each process saw them; result.json says
    which card that was. A process on two devices is shown, not hidden."""
    make_export(tmp_path / capture.RAW_DIR)
    data = capture.read(H20, tmp_path)
    processes = [
        {"pid": 100, "device": {"ordinal": 1, "uuid": "aa"}},
        {"pid": 101, "device": {"ordinal": 0}},
    ]
    matched = capture.match_processes(data, processes)
    assert matched[100] == {
        "device": {"ordinal": 1, "uuid": "aa"},
        "trace_devices": [1],
        "one_device": True,
        "kernels": 1,
    }
    assert matched[101]["device"] == {"ordinal": 0} and matched[101]["one_device"]


def test_hardware_counters_are_refused_until_they_exist(tmp_path):
    with pytest.raises(NotImplementedError, match="PR 14"):
        Nvidia().collector_command(HardwareMode.DIRECT, False, {}, tmp_path)
    assert capture.available(H20, HardwareMode.SUDO)[0] is False


def test_the_trace_is_available_when_nsys_is(fake_nsys):
    ok, why = capture.available(H20, HardwareMode.OFF)
    assert ok and str(fake_nsys) in why


def test_a_secret_in_the_collectors_report_is_found_by_name_and_the_report_deleted(
    tmp_path, fake_nsys, monkeypatch
):
    """Review-18: nsys's report holds environments (on H20 even other processes'). The
    report stays in the run's out_dir, the search for secrets over the raw files names
    what it holds, and read() deletes it even when reading fails. Nothing of it but
    kernel facts would go further."""
    monkeypatch.setenv("WP_CANARY_TOKEN", "FAKE-canary-value-not-a-real-secret")
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    copy = runner.make_copy(source, inputs, tmp_path / "work", "orig")
    out_dir = copy.parent / "r1"
    spec = RunSpec(
        run=[sys.executable, "-c", "pass"],
        env={"WP_PASS_ALONG": "FAKE-canary-value-not-a-real-secret"},
    )
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, out_dir)
    out = runner.run(copy, spec, RunPlan(calls=1), prefix, {}, out_dir)
    assert out.exit_code == 0 and "WP_CANARY_TOKEN" in out.leaked
    report = capture.raw_files(out_dir)
    assert [p.name for p in report] == ["collect.nsys-rep", capture.LAUNCH_FILE]
    assert "WP_CANARY_TOKEN" in runner.leaked(report, os.environ)
    with pytest.raises(subprocess.CalledProcessError):
        capture.read(H20, out_dir)
    assert capture.raw_files(out_dir) == [] and not (out_dir / capture.RAW_DIR).exists()


def test_capture_data_carries_kernel_facts_only():
    """No text from the report but kernel names: source and visible devices are the
    engine's and the launcher's own."""
    import dataclasses

    from weaveprof.model import CaptureData

    assert [f.name for f in dataclasses.fields(CaptureData)] == [
        "source",
        "visible_devices",
        "kernels",
        "names",
        "mangled",
    ]
    from weaveprof.platforms.nvidia import KERNEL

    assert KERNEL.names == ("pid", "device", "start", "end", "name")


def test_the_profiled_kernels_launches_are_taken_by_its_mangled_name_per_process(tmp_path):
    """Other kernels in the range are left out; a process that never launched it has
    none (review 18)."""
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    data = capture.read(H20, tmp_path)
    found = capture.profiled_launches(data, "_Z4gemmv", [100, 101, 102])
    assert {pid: d.tolist() for pid, d in found.items()} == {100: [600], 101: [], 102: []}
