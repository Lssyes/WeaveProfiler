"""The launcher and the CUDA trace without a GPU: a fake nsys runs the program it is given."""

import json
import os
import sqlite3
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
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, Path("/tmp/raw"))
    assert prefix[:3] == [sys.executable, "-I", "-c"] and prefix[-1] == "--"
    assert json.loads(prefix[prefix.index("--platform") + 1]) == {"name": "H20", "vendor": "nvidia"}
    assert "--trace-only" in prefix and prefix[prefix.index("--raw") + 1] == "/tmp/raw"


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
    raw = tmp_path / "raw"
    spec = RunSpec(
        run=["/bin/sh", "-c", 'echo "$CUDA_VISIBLE_DEVICES" > seen.txt'],
        wrap=["env", "CUDA_VISIBLE_DEVICES=2"],  # what a GPU lock does
        env={"PYTHONPATH": str(copy)},
    )
    prefix = capture.command_prefix(H20, HardwareMode.OFF, True, raw)
    out = runner.run(copy, spec, RunPlan(calls=1), prefix, {}, tmp_path / "r1")
    assert out.exit_code == 0, out.log.read_text()
    seen = json.loads((raw / capture.LAUNCH_FILE).read_text())
    assert seen["visible_devices"] == "2" and (copy / "seen.txt").read_text().strip() == "2"
    args = (fake_nsys / "nsys_args.txt").read_text().split("\n")
    assert args[0] == "profile" and "--trace=cuda" in args
    assert "--capture-range=cudaProfilerApi" in args and f"--output={raw / 'collect'}" in args


def make_export(raw: Path) -> None:
    """The two tables of nsys's SQLite export the reader uses, with two processes."""
    raw.mkdir()
    (raw / capture.LAUNCH_FILE).write_text(json.dumps({"visible_devices": "4,5"}))
    with sqlite3.connect(raw / "collect.sqlite") as db:
        db.execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")
        db.execute(
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL"
            " (globalPid INTEGER, deviceId INTEGER, start INTEGER, end INTEGER,"
            " demangledName INTEGER)"
        )
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", [(7, "gemm"), (9, "reduce")])
        db.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)",
            [((101 << 24) | 5, 0, 300, 900, 9), ((100 << 24) | 5, 1, 100, 700, 7)],
        )


def test_kernel_windows_are_read_and_the_raw_collection_deleted(tmp_path):
    raw = tmp_path / "raw"
    make_export(raw)
    data = capture.read(H20, raw)
    assert data.source == "nsys cuda trace" and data.visible_devices == "4,5"
    assert data.names == ("gemm", "reduce")  # in order of first start
    assert data.kernels.tolist() == [(100, 1, 100, 700, 0), (101, 0, 300, 900, 1)]
    assert not raw.exists()


def test_hardware_counters_are_refused_until_they_exist(tmp_path):
    with pytest.raises(NotImplementedError, match="PR 14"):
        Nvidia().collector_command(HardwareMode.DIRECT, False, {}, tmp_path)
    assert capture.available(H20, HardwareMode.SUDO)[0] is False


def test_the_trace_is_available_when_nsys_is(fake_nsys):
    ok, why = capture.available(H20, HardwareMode.OFF)
    assert ok and str(fake_nsys) in why
