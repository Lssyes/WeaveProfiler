"""The launcher and the CUDA trace without a GPU: a fake nsys runs the program it is given."""

import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from weaveprof import capture, runner
from weaveprof.formats.run import RunSpec
from weaveprof.formats.vocab import HardwareMode
from weaveprof.model import RunPlan
from weaveprof.platforms import load
from weaveprof.platforms.nvidia import Nvidia

H20 = load("h20")
ON = {"protected_symlinks": 1, "protected_regular": 1}  # the protections, read already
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
    assert "--capture-range=cudaProfilerApi" in args and "--force-overwrite=true" not in args
    (output,) = [a for a in args if a.startswith("--output=")]
    assert re.fullmatch(re.escape(f"--output={raw / 'collect-'}") + "[0-9a-f]{16}", output)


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


# --- hardware counters (PR 14): no real sudo, nvidia-smi or GPU here ------------------

FAKE_SMI = """#!/bin/sh
printf '0, GPU-aaaa0000-1111\\n1, GPU-bbbb0000-2222\\n2, GPU-cccc0000-3333\\n'
"""
# Stands in for sudo: writes its arguments down and runs them with a cleared environment,
# as sudo's env_reset does (only PATH kept, HOME root's).
FAKE_SUDO = """#!/bin/sh
printf '%s\\n' "$@" > "$(dirname "$0")/sudo_args.txt"
shift  # -n
exec env -i PATH="$PATH" HOME=/root USER=root SUDO_USER=me "$@"
"""
# Stands in for a raised nsys: notes its TMPDIR, skips its options, sets its injection
# variables, runs the program.
FAKE_RAISED_NSYS = """#!/bin/sh
printf '%s\\n' "$TMPDIR" > "$(dirname "$0")/nsys_tmpdir.txt"
shift  # profile
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do shift; done
NSYS_FAKE=1 NSYS_AGENT_TMP_DIR="$TMPDIR" LD_PRELOAD=inject.so exec "$@"
"""


@pytest.fixture
def tools(tmp_path, monkeypatch):
    bin_dir = tmp_path / "tools"
    bin_dir.mkdir()
    for name, text in (("nvidia-smi", FAKE_SMI), ("sudo", FAKE_SUDO), ("nsys", FAKE_RAISED_NSYS)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return bin_dir


def test_with_sudo_only_nsys_is_raised_and_it_runs_the_program_as_the_caller(tmp_path, monkeypatch):
    from weaveprof.platforms import nvidia

    monkeypatch.setattr(
        nvidia, "_trusted_nsys", lambda p, full=False: ("/opt/nsys/bin/nsys", [], [], full)
    )
    monkeypatch.setattr(nvidia, "_user", lambda: "me")
    monkeypatch.setattr(nvidia, "_nsys", lambda: "/usr/local/bin/nsys")
    devices = [(3, "GPU-a"), (5, "GPU-b")]
    with pytest.raises(PermissionError, match="only where the caller may run any command"):
        Nvidia().collector_command(HardwareMode.SUDO, False, {}, tmp_path, H20, devices)
    raised = Nvidia().collector_command(HardwareMode.SUDO, False, {}, tmp_path, H20, devices, True)
    # Review 24: the raised nsys's TMPDIR on sudo's command line, a new 0700 directory of
    # the caller's inside the raw directory; never --preserve-env.
    temp = tmp_path / "tmp"
    assert raised[:6] == [
        "sudo",
        "-n",
        f"TMPDIR={temp}",
        "/opt/nsys/bin/nsys",
        "profile",
        "--run-as=me",
    ]
    assert temp.is_dir() and stat.S_IMODE(temp.stat().st_mode) == 0o700
    for made in ("nvidia", "nvidia/nsight_systems", "nvidia/nsight_systems/telemetry-0"):
        assert stat.S_IMODE((temp / made).stat().st_mode) == 0o700  # made beforehand, no sticky
    assert not [a for a in raised if a.startswith("--preserve-env")]
    assert "--gpu-metrics-devices=3,5" in raised and "--gpu-metrics-set=gh100" in raised
    assert "--gpu-metrics-frequency=200000" in raised
    assert not [a for a in raised if a.startswith(("-e", "--env-var"))]  # no values in argv
    direct = Nvidia().collector_command(HardwareMode.DIRECT, False, {}, tmp_path, H20, devices)
    assert direct[:2] == ["/usr/local/bin/nsys", "profile"] and "sudo" not in direct
    timed = Nvidia().collector_command(HardwareMode.SUDO, True, {}, tmp_path / "t", H20, devices)
    assert "sudo" not in timed and not [a for a in timed if "gpu-metrics" in a]


def test_the_devices_to_sample_are_the_ones_the_lock_gave(tools):
    every = [(0, "GPU-aaaa0000-1111"), (1, "GPU-bbbb0000-2222"), (2, "GPU-cccc0000-3333")]
    nv = Nvidia()
    assert nv.hardware_devices({}) == every
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "2,0"}) == [every[2], every[0]]
    assert nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "GPU-bbbb0000"}) == [every[1]]
    with pytest.raises(ValueError, match="not one GPU"):
        nv.hardware_devices({"CUDA_VISIBLE_DEVICES": "7"})


def test_the_sudo_mode_runs_only_the_nsys_the_description_names(tools):
    """User's decision 29: not the first nsys on PATH (H20: the CUDA toolkit's), only the
    description's; when it is not there, the mode is not available and sudo is not asked.
    Review 24: without full password-free sudo it is not offered at all."""
    ok, why = capture.available(H20, HardwareMode.SUDO, False, ON)
    assert not ok and "only where the caller may run any command" in why
    with pytest.raises(ValueError, match="never starts sudo itself"):
        capture.available(H20, HardwareMode.SUDO, True)  # the protections not read: refused
    ok, why = capture.available(H20, HardwareMode.SUDO, True, ON)
    assert not ok and H20.sudo_collector in why and "not there" in why
    assert not (tools / "sudo_args.txt").exists()  # sudo was not even asked
    none = H20.model_copy(update={"sudo_collector": None})
    assert "names no collector" in capture.available(none, HardwareMode.SUDO, True, ON)[1]
    facts = capture.collector_facts(H20, HardwareMode.SUDO, True)
    assert facts["collector"] == H20.sudo_collector and "not there" in facts["refused"]


def _install(tmp_path):
    """A stand-in installation: version/target-linux-x64/nsys and version/host-linux-x64/lib.so,
    755 throughout. The test's own files stand for root's: the caller is someone else."""
    version = tmp_path / "nsight" / "2026.1.3"
    (version / "target-linux-x64").mkdir(parents=True)
    (version / "host-linux-x64").mkdir()
    nsys = version / "target-linux-x64" / "nsys"
    nsys.write_text("")
    (version / "host-linux-x64" / "lib.so").write_text("")
    for p in (nsys, version / "host-linux-x64" / "lib.so", *nsys.parents):
        if p.is_relative_to(tmp_path):
            p.chmod(0o755)
    return version, nsys


def _never(p):  # the caller (someone else) may write nothing by an ACL
    return False


def test_what_a_raised_nsys_runs_must_be_out_of_the_callers_reach(tmp_path):
    """User's decision 29: nothing on nsys's way, nor in its installation, may be the
    caller's, writable by anyone, or writable by a group of the caller's. Writable by a
    group the caller is not in passes, and is said when root does not own it."""
    from weaveprof.platforms.nvidia import _trust

    me, gid = os.getuid(), os.getgid()
    other = me + 1
    version, nsys = _install(tmp_path)
    version.chmod(0o775)  # group-writable, by the test's own group
    found = _trust(nsys, other, set(), _never)  # the caller is not in that group: passes
    assert any(str(version) in w and "mode=775" in w for w in found)
    with pytest.raises(PermissionError, match="a group of the caller's"):
        _trust(nsys, other, {gid}, _never)
    with pytest.raises(PermissionError, match="the caller owns it"):
        _trust(nsys, me, set(), _never)
    version.chmod(0o755)
    (version / "host-linux-x64" / "lib.so").chmod(0o757)
    with pytest.raises(PermissionError, match="anyone may write it"):
        _trust(nsys, other, set(), _never)


def test_what_the_caller_may_write_by_an_acl_is_refused(tmp_path):
    """Review 23 recheck: mode bits do not show ACLs; the kernel's own answer counts."""
    from weaveprof.platforms.nvidia import _trust

    version, nsys = _install(tmp_path)
    lib = version / "host-linux-x64" / "lib.so"
    with pytest.raises(PermissionError, match="bits or an ACL"):
        _trust(nsys, os.getuid() + 1, set(), lambda p: p == lib)


def test_links_are_followed_hop_by_hop_into_what_they_lead_to(tmp_path):
    """A dangling link is checked up to the nearest place that exists; each hop's
    directory is checked; a directory link out of the tree is walked into."""
    from weaveprof.platforms.nvidia import _trust

    other = os.getuid() + 1
    version, nsys = _install(tmp_path)
    lib_dir = version / "host-linux-x64"
    open_dir = tmp_path / "open"
    open_dir.mkdir()
    open_dir.chmod(0o777)
    (lib_dir / "plugin.so").symlink_to(open_dir / "missing" / "plugin.so")  # dangling
    with pytest.raises(PermissionError, match=f"{open_dir}.*anyone may write it"):
        _trust(nsys, other, set(), _never)
    (lib_dir / "plugin.so").unlink()
    hop, final = tmp_path / "hop", tmp_path / "final"
    hop.mkdir()
    final.mkdir()
    final.chmod(0o755)
    (final / "real.so").write_text("")
    (final / "real.so").chmod(0o755)
    (hop / "b.so").symlink_to(final / "real.so")
    (lib_dir / "a.so").symlink_to(hop / "b.so")  # a -> hop/b -> final/real
    hop.chmod(0o777)  # the middle hop's directory: anyone could repoint b
    with pytest.raises(PermissionError, match=f"{hop}.*anyone may write it"):
        _trust(nsys, other, set(), _never)
    hop.chmod(0o755)
    _trust(nsys, other, set(), _never)
    (lib_dir / "a.so").unlink()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    elsewhere.chmod(0o755)
    (elsewhere / "inner.so").write_text("")
    (elsewhere / "inner.so").chmod(0o757)  # inside a 755 directory the link leads to
    (lib_dir / "plugins").symlink_to(elsewhere)
    with pytest.raises(PermissionError, match="inner.so.*anyone may write it"):
        _trust(nsys, other, set(), _never)


def test_a_sticky_world_writable_directory_is_allowed_above_the_tree_only(tmp_path):
    """Review 23 recheck: /tmp-like directories above the installation pass (no one can
    rename or remove what is not theirs); inside it, anyone could add a file: refused."""
    from weaveprof.platforms.nvidia import _trust

    other = os.getuid() + 1
    sticky = tmp_path / "shared"
    sticky.mkdir()
    version, nsys = _install(sticky)
    sticky.chmod(0o1777)
    _trust(nsys, other, set(), _never)
    (version / "host-linux-x64" / "plugins").mkdir()
    (version / "host-linux-x64" / "plugins").chmod(0o1777)
    with pytest.raises(PermissionError, match="plugins.*anyone may write it"):
        _trust(nsys, other, set(), _never)


def test_the_callers_groups_include_what_the_process_carries():
    from weaveprof.platforms.nvidia import _caller_groups

    groups = _caller_groups(os.getuid())
    assert set(os.getgroups()) | {os.getgid(), os.getegid()} <= groups


def test_direct_without_permission_says_why(tmp_path, monkeypatch):
    bin_dir = tmp_path / "b"
    bin_dir.mkdir()
    (bin_dir / "nsys").write_text("#!/bin/sh\necho 'GPU 0 - Insufficient privilege, see ERR'\n")
    (bin_dir / "nsys").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    ok, why = capture.available(H20, HardwareMode.DIRECT)
    assert not ok and "ERR_NVGPUCTRPERM" in why


def test_with_sudo_the_program_gets_its_own_environment_back_from_a_private_file(
    tmp_path, tools, monkeypatch
):
    """sudo clears the environment; the program must still get the run's, plus what the
    collector set for its injection, and the file that carried it is gone."""
    from weaveprof.platforms import nvidia

    monkeypatch.setattr(
        nvidia, "_trusted_nsys", lambda p, full=False: (str(tools / "nsys"), [], [], full)
    )
    monkeypatch.setattr(nvidia, "_user", lambda: "me")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RUN_VARIABLE", "from run.json")
    monkeypatch.setenv("LD_PRELOAD", "mine.so")
    raw, seen = tmp_path / "out" / capture.RAW_DIR, tmp_path / "seen.json"
    program = [
        sys.executable,
        "-c",
        f"import json, os; json.dump(dict(os.environ), open({str(seen)!r}, 'w'))",
    ]
    child = os.fork()
    if child == 0:  # the launcher becomes the collector: only in a child
        try:
            capture.launch(H20, HardwareMode.SUDO, False, raw, program, full_sudo=True)
        finally:
            os._exit(99)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    env = json.loads(seen.read_text())
    assert env["RUN_VARIABLE"] == "from run.json" and env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["NSYS_FAKE"] == "1" and env["LD_PRELOAD"] == "inject.so mine.so"
    assert "SUDO_USER" not in env and env.get("HOME") != "/root"
    assert not (raw / capture.ENV_FILE).exists()
    args = (tools / "sudo_args.txt").read_text().split("\n")
    assert args[:5] == [
        "-n",
        f"TMPDIR={raw / 'tmp'}",
        str(tools / "nsys"),
        "profile",
        "--run-as=me",
    ]
    # The raised nsys had the run's private TMPDIR; the program got its own back.
    assert (tools / "nsys_tmpdir.txt").read_text().strip() == str(raw / "tmp")
    assert env.get("TMPDIR") != str(raw / "tmp")
    facts = json.loads((raw.parent / capture.COLLECTOR_FILE).read_text())
    assert facts["collector"] == str(tools / "nsys") and facts["full_sudo"]
    # The program's first step noted where nsys told its injection to keep files.
    entered = json.loads((raw / capture.ENTER_FILE).read_text())
    assert entered == {"NSYS_AGENT_TMP_DIR": str(raw / "tmp")}
    assert "--gpu-metrics-devices=1" in args and "from run.json" not in "".join(args)
    launched = json.loads((raw / capture.LAUNCH_FILE).read_text())
    assert launched["mode"] == "sudo" and launched["hardware_devices"] == [[1, "GPU-bbbb0000-2222"]]


def test_gpu_metrics_are_read_as_the_descriptions_curves(tmp_path):
    """Per device: the samples' times and each curve, its metrics summed and scaled (H20:
    Tensor Active x 4); curves whose metrics the collection lacked are NaN and listed."""
    raw = tmp_path / capture.RAW_DIR
    make_export(raw)
    with sqlite3.connect(raw / "collect.sqlite") as db:
        db.execute(
            "CREATE TABLE TARGET_INFO_GPU_METRICS"
            " (typeId INTEGER, metricId INTEGER, metricName TEXT)"
        )
        db.execute(
            "CREATE TABLE GPU_METRICS"
            " (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)"
        )
        names = [
            "Tensor Active [Throughput %]",
            "SMs Active [Throughput %]",
            "DRAM Read Bandwidth [Throughput %]",
            "DRAM Write Bandwidth [Throughput %]",
        ]
        db.executemany(
            "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?, ?)",
            [(t, i, n) for t in (7, 9) for i, n in enumerate(names)],
        )
        rows = [
            (1000 + 5 * k, t, i, 10.0 + i + k + (100 if t == 9 else 0))
            for t in (7, 9)
            for k in range(3)
            for i in range(4)
        ]
        db.executemany("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)", rows)
    launched = json.loads((raw / capture.LAUNCH_FILE).read_text())
    launched["hardware_devices"] = [[4, "GPU-aaaa0000-1111"], [6, "GPU-bbbb0000-2222"]]
    (raw / capture.LAUNCH_FILE).write_text(json.dumps(launched))
    data = capture.read(H20, tmp_path)
    hw = data.hardware
    assert hw.frequency_hz == 200000 and set(hw.samples) == {4, 6}
    assert hw.uuids == {4: "aaaa00001111", 6: "bbbb00002222"}
    first = hw.samples[4]
    assert first["time"].tolist() == [1000, 1005, 1010]
    assert first["tensor_active_pct"].tolist() == [40.0, 44.0, 48.0]  # (10 + k) x 4
    assert first["sm_active_pct"].tolist() == [11.0, 12.0, 13.0]
    assert first["memory_bw_pct"].tolist() == [25.0, 27.0, 29.0]  # read + write
    assert np.isnan(first["link_tx_pct"]).all() and hw.missing == ("link_tx_pct", "link_rx_pct")
    assert hw.samples[6]["sm_active_pct"].tolist() == [111.0, 112.0, 113.0]
    assert not raw.exists()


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
    assert re.fullmatch(r"collect-[0-9a-f]{16}\.nsys-rep", report[0].name)
    assert report[1].name == capture.LAUNCH_FILE
    assert "WP_CANARY_TOKEN" in runner.leaked(report, os.environ)
    with pytest.raises(subprocess.CalledProcessError):
        capture.read(H20, out_dir)
    assert capture.raw_files(out_dir) == [] and not (out_dir / capture.RAW_DIR).exists()


def test_capture_data_carries_kernel_facts_only():
    """No text from the report but kernel names: source and visible devices are the
    engine's and the launcher's own. The hardware curves (PR 14) are numbers: their
    names come from the device description, the UUIDs from the launcher's own query."""
    import dataclasses

    from weaveprof.model import CaptureData, HardwareData

    assert [f.name for f in dataclasses.fields(CaptureData)] == [
        "source",
        "visible_devices",
        "kernels",
        "names",
        "mangled",
        "hardware",
    ]
    assert [f.name for f in dataclasses.fields(HardwareData)] == [
        "source",
        "frequency_hz",
        "samples",
        "uuids",
        "missing",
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


def test_the_program_step_refuses_anything_but_the_caller(tmp_path):
    """Review 23: before the program is started, the step the raised collector started
    checks real, effective and saved ids, groups, capabilities and open descriptors;
    anything off: the program is not started, the reasons are said, exit 97."""
    me, gid = os.getuid(), os.getgid()
    groups = set(capture._login_groups(me, gid))
    assert capture.not_the_caller(me, gid, groups) == []
    assert "not " + str(me + 1) in capture.not_the_caller(me + 1, gid, groups)[0]
    assert "groups" in capture.not_the_caller(me, gid, groups | {4242})[0]
    env_file = tmp_path / "env.json"
    env_file.write_text("{}")
    started = tmp_path / "started"
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from weaveprof import capture; capture._enter()",
            "--uid",
            str(me + 1),
            "--gid",
            str(gid),
            "--groups",
            ",".join(map(str, groups)),
            "--env",
            str(env_file),
            "--keep",
            "NSYS_",
            "--",
            "touch",
            str(started),
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == capture.NOT_THE_CALLER and "not started" in done.stderr
    assert not started.exists() and env_file.exists()  # not even read


def test_only_the_listed_injection_variables_come_back_from_the_collector():
    """The run's environment whole, plus by name what the collector set for its
    injection; sudo's own variables and anything else of root's stay out."""
    collector = {
        "NSYS_A": "1",
        "CUPTI_B": "2",
        "LD_PRELOAD": "inject.so",
        "LD_PRELOADX": "no",
        "HOME": "/root",
        "USER": "root",
        "SUDO_COMMAND": "nsys profile ...",
        "__GL_X": "no",
    }
    keep = Nvidia.collector_variables
    env = capture.injected({"HOME": "/work/home", "LD_PRELOAD": "mine.so"}, collector, keep)
    assert env == {
        "HOME": "/work/home",
        "LD_PRELOAD": "inject.so mine.so",
        "NSYS_A": "1",
        "CUPTI_B": "2",
    }


def test_the_whole_nsys_installation_is_what_must_be_roots():
    """S0 on H20: the real file is .../nsight-systems/2026.1.3/target-linux-x64/nsys; the
    libraries it loads are under host-linux-x64 too, so the version's directory is checked."""
    from weaveprof.platforms.nvidia import _install_root

    version = Path("/opt/nvidia/nsight-systems/2026.1.3")
    assert _install_root(version / "target-linux-x64" / "nsys") == version
    assert _install_root(version / "host-linux-x64" / "nsys") == version
    assert _install_root(Path("/usr/local/cuda/bin/nsys")) == Path("/usr/local/cuda")
    assert _install_root(Path("/opt/tools/nsys")) == Path("/opt/tools")


def test_a_directory_the_caller_owns_is_refused_inside_what_nsys_loads(tmp_path):
    """`_Trust.inside`, as for the installation: a directory the caller made could hold its
    links. (Review 24: /tmp/nvidia is no longer a raised nsys's temporary directory.)"""
    from weaveprof.platforms import nvidia

    assert not hasattr(nvidia, "SUDO_TEMP")
    made = tmp_path / "nvidia"
    made.mkdir()
    made.chmod(0o755)
    with pytest.raises(PermissionError, match="the caller owns it"):
        nvidia._Trust(os.getuid(), set(), _never).inside(made)
    nvidia._Trust(os.getuid() + 1, set(), _never).inside(made)  # someone else's: passes


def test_with_full_sudo_the_path_checks_are_recorded_not_enforced(tmp_path):
    """User's decision 30: where the caller may already run anything with sudo without a
    password, what only the caller could change is recorded (and said in env.hardware),
    not refused. Review 24: without full sudo the sudo mode is not offered at all."""
    from weaveprof.platforms import nvidia

    _, nsys = _install(tmp_path)  # the test's own files: the caller owns them all
    described = H20.model_copy(update={"sudo_collector": str(nsys)})
    with pytest.raises(PermissionError, match="only where the caller may run any command"):
        nvidia._trusted_nsys(described, False)
    assert not capture.available(described, HardwareMode.SUDO, False, ON)[0]
    path, _, waived, full = nvidia._trusted_nsys(described, True)
    assert path == str(nsys.resolve()) and full
    assert waived and all("the caller owns it" in w for w in waived)
    facts = capture.collector_facts(described, HardwareMode.SUDO, True)
    assert facts["full_sudo"] and facts["path_checks_not_enforced"] == waived
    assert "only the caller could change" in facts["note"] and "only_login_user" in facts
    assert "not try on purpose" in facts["note"]


@pytest.mark.parametrize(
    ("listing", "full"),
    [
        ("    (ALL) NOPASSWD: ALL", True),
        ("    (ALL : ALL) NOPASSWD: ALL", True),
        ("    (root) NOPASSWD: SETENV: ALL", True),
        ("    (ALL) ALL", False),  # a password is asked
        ("    (root) NOPASSWD: /usr/bin/nsys", False),  # not every command
        ("    (bob) NOPASSWD: ALL", False),  # not as root
        ("    (ALL) NOPASSWD: NOSETENV: ALL", False),  # TMPDIR= could not be given
        ("Matching Defaults entries:\n    env_reset, env_keep=ALL", False),
    ],
)
def test_full_sudo_is_read_from_the_listing_in_memory(listing, full):
    """Review 23, third recheck: one `sudo -n -l`, its rules read for one that is ALL,
    NOPASSWD, as root or ALL; only the answer is kept."""
    from weaveprof.platforms import nvidia

    text = f"User me may run the following commands on h:\n{listing}\n"
    assert nvidia._grants_everything(text) is full


def test_full_sudo_asks_one_listing_and_keeps_only_the_answer(tmp_path, monkeypatch):
    """`sudo -n -l` with no command (listing mode, nothing run as root), here a fake sudo:
    exit 0 with a full rule: True; a non-zero exit: False."""
    from tests.conftest import REAL_SUDO_LISTING
    from weaveprof.platforms import nvidia

    bin_dir = tmp_path / "b"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(nvidia, "_sudo_listing", REAL_SUDO_LISTING)
    for code, full in ((0, True), (1, False)):
        (bin_dir / "sudo").write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {bin_dir}/args.txt\n"
            "echo '    (ALL) NOPASSWD: ALL'\n"
            f"exit {code}\n"
        )
        (bin_dir / "sudo").chmod(0o755)
        assert nvidia._full_sudo() is full
        assert (bin_dir / "args.txt").read_text().split() == ["-n", "-l"]


def test_with_full_sudo_what_anyone_may_write_is_refused_unless_the_caller_logs_in_alone(tmp_path):
    """Supervisor's rule after review 23's third recheck: full sudo waives what the caller
    itself could change; what anyone could change (o+w) only when no one else can log in."""
    from weaveprof.platforms.nvidia import _Trust

    other = os.getuid() + 1
    version, nsys = _install(tmp_path)
    (version / "host-linux-x64" / "lib.so").chmod(0o757)
    with pytest.raises(PermissionError, match="anyone may write it"):
        _Trust(other, set(), _never, lenient=True, lenient_others=False).collector(nsys)
    trust = _Trust(other, set(), _never, lenient=True, lenient_others=True)
    trust.collector(nsys)
    assert any("lib.so" in w and "anyone may write it" in w for w in trust.waived)
    (version / "host-linux-x64" / "lib.so").chmod(0o755)
    own = _Trust(os.getuid(), set(), _never, lenient=True, lenient_others=False)
    own.collector(nsys)  # the caller's own files: waived with full sudo
    assert own.waived and all("the caller owns it" in w for w in own.waived)


def test_roots_new_entries_are_found_by_path_never_by_content(tmp_path):
    """Review 24: no guessing names; whatever is new of root's under the scanned temporary
    directories, to a depth, the run's own directory left out. Here the test's own uid
    stands for root."""
    tree = tmp_path / "tmp"
    (tree / "nvidia" / "nsight_systems").mkdir(parents=True)
    (tree / "old.txt").write_text("x")
    work = tree / "weaveprof-work"
    work.mkdir()
    scanned = ((str(tree), 4),)
    before = capture.root_entries(work, scanned, owner=os.getuid())
    assert str(tree / "old.txt") in before and str(work) not in before
    (tree / "nsys-report-acf2.nsys-rep").write_text("x")
    (tree / "nvidia" / "nsight_systems" / "session-1").mkdir()
    (tree / "nvidia" / "nsight_systems" / "session-1" / "x.qdstrm").write_text("x")
    (work / "collect-1.nsys-rep").write_text("x")  # the run's own: not looked at
    time.sleep(0.01)
    (tree / "old.txt").write_text("changed")
    after = capture.root_entries(work, scanned, owner=os.getuid())
    found = capture.new_root_entries(before, after)
    paths = [f["path"] for f in found]
    assert paths == sorted(
        [
            str(tree / "nsys-report-acf2.nsys-rep"),
            str(tree / "nvidia" / "nsight_systems" / "session-1"),
            str(tree / "nvidia" / "nsight_systems" / "session-1" / "x.qdstrm"),
            str(tree / "old.txt"),
        ]
    )
    report = next(f for f in found if f["path"].endswith(".nsys-rep"))
    assert report["root_must_remove"] and report["mode"] and "readable_by" in report
    assert "changed" in next(f for f in found if f["path"].endswith("old.txt"))["what"]
    deep = capture.root_entries(work, ((str(tree), 2),), owner=os.getuid())
    assert str(tree / "nvidia" / "nsight_systems") in deep
    assert not any("session-1" in p for p in deep)  # past the depth


GOOD_LOG = """Collecting data...
Generating '{raw}/tmp/nsys-report-a450.qdstrm'
\r[1/1] [8%    ] collect-1.nsys-rep\r[1/1] [100%] collect-1.nsys-rep
Generated:
\t{raw}/collect-1.nsys-rep
"""
# S1's link probe on H20 (c08): blocked from --output, nsys put the report in /tmp.
FELL_BACK_LOG = """Generating '/tmp/nsys-report-acf2.qdstrm'
[1/1] [100%] nsys-report-acf2.nsys-rep
Generated:
\t/tmp/nsys-report-acf2.nsys-rep
Failed to create '{raw}/collect-1.nsys-rep': File exists.
Use `--force-overwrite true` to overwrite existing files.
"""


def test_what_a_raised_nsys_prints_must_say_it_wrote_only_in_the_run(tmp_path):
    """Review 24: nsys's own words: Generating and Generated paths in the raw directory,
    the report exactly --output's, no Failed to create; neither line said: a failure."""
    raw = tmp_path / "raw"
    output = str(raw / "collect-1")
    nv = Nvidia()
    assert nv.raised_output(GOOD_LOG.format(raw=raw), raw, output) == []
    found = nv.raised_output(FELL_BACK_LOG.format(raw=raw), raw, output)
    whats = " | ".join(f["what"] for f in found)
    assert "Failed to create" in whats and "/tmp/nsys-report-acf2.qdstrm, outside" in whats
    assert "/tmp/nsys-report-acf2.nsys-rep, outside" in whats and "not " + output in whats
    assert {f.get("path") for f in found} >= {
        "/tmp/nsys-report-acf2.qdstrm",
        "/tmp/nsys-report-acf2.nsys-rep",
    }
    silent = nv.raised_output("probe done\n", raw, output)
    assert len(silent) == 2 and "no Generating" in silent[0]["what"]
    other = GOOD_LOG.format(raw=raw).replace("collect-1.nsys-rep", "collect-2.nsys-rep")
    assert "not " + output in nv.raised_output(other, raw, output)[0]["what"]


def _findings(out, work, watched=None):
    return capture.after_raised(H20, out, {}, work, watched)["findings"]


def test_after_a_raised_run_a_linked_raw_directory_and_what_nsys_printed_are_judged(
    tmp_path, monkeypatch
):
    """The raw directory and nsys's temporary one must still be the caller's directories;
    no launch.json: nsys was not started, its output is not looked for; with it, what nsys
    printed and where it told its injection to keep files (enter.json) are judged."""
    work = tmp_path / "work"
    out = work / "runs" / "run6"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    out.mkdir(parents=True)
    (out / capture.RAW_DIR).symlink_to(elsewhere)
    monkeypatch.setattr(capture, "root_entries", lambda skip, *a, **k: {})
    found = _findings(out, work)
    assert len(found) == 1 and "not the caller's directory" in found[0]["what"]
    (out / capture.RAW_DIR).unlink()
    raw = out / capture.RAW_DIR
    (raw / "tmp").mkdir(parents=True)
    assert _findings(out, work) == []
    launched = {"collector": ["sudo", f"--output={raw / 'collect-1'}"]}
    (raw / capture.LAUNCH_FILE).write_text(json.dumps(launched))
    (out / "run.log").write_text(GOOD_LOG.format(raw=raw) + "sudo: a note of sudo's\n")
    assert "no enter.json" in _findings(out, work)[0]["what"]
    (raw / capture.ENTER_FILE).write_text(json.dumps({"NSYS_AGENT_TMP_DIR": str(raw / "tmp")}))
    report = capture.after_raised(H20, out, {}, work)
    assert report["findings"] == [] and report["sudo"] == ["sudo: a note of sudo's"]
    assert len(report["precreated_not_kept"]) == 3  # not made here
    (raw / capture.ENTER_FILE).write_text(json.dumps({"NSYS_AGENT_TMP_DIR": "/tmp"}))
    assert "not in the run's" in _findings(out, work)[0]["what"]
    (raw / capture.ENTER_FILE).write_text(json.dumps({"NSYS_AGENT_TMP_DIR": str(raw / "tmp")}))
    (out / "run.log").write_text(FELL_BACK_LOG.format(raw=raw))
    assert len(_findings(out, work)) == 4


def test_roots_files_seen_while_the_run_lasted_are_judged_by_the_fixed_list(tmp_path, monkeypatch):
    """Review 24, second recheck: the two things on the list pass only as root's regular files
    neither group nor others may write, holding no secret's value, gone after the run; any
    other of nsys's names, or anything in /tmp/nvidia, is a finding; other names are said."""
    work = tmp_path / "work"
    out = work / "runs" / "run6"
    (out / capture.RAW_DIR / "tmp").mkdir(parents=True)
    monkeypatch.setattr(capture, "root_entries", lambda skip, *a, **k: {})

    def seen(path, mode="644", regular=True, **more):
        record = {"path": path, "kind": "file", "regular": regular, "uid": 0, "mode": mode}
        return {path: record | {"first_seen_s": 0.5, "values_held": [], "values_checked": 5} | more}

    config = "/tmp/injection_config_0123abcd"
    sem = "/dev/shm/sem.NSys-process_waiter-376411-4026544993-2026.1.3"
    report = capture.after_raised(H20, out, {}, work, seen(config) | seen(sem))
    assert report["findings"] == [] and len(report["transient"]) == 2
    assert "group or others may write" in _findings(out, work, seen(config, "666"))[0]["what"]
    held = seen(config, values_held=["SOME_API_KEY"])
    assert "held the values of ['SOME_API_KEY']" in _findings(out, work, held)[0]["what"]
    unread = {config: {**seen(config)[config], "values": "not searched: x"}}
    del unread[config]["values_held"]
    assert "could not be searched" in _findings(out, work, unread)[0]["what"]
    assert "not a regular file" in _findings(out, work, seen(config, regular=False))[0]["what"]
    left = tmp_path / "injection_config_feedbeef"
    left.write_text("x")
    monkeypatch.setattr(Nvidia, "raised_transient", (re.compile(re.escape(str(left))),))
    assert "still there" in _findings(out, work, seen(str(left)))[0]["what"]
    other = _findings(out, work, seen("/tmp/nsys-report-acf2.qdstrm"))
    assert "the collector's, seen while the run lasted" in other[0]["what"]
    tree = _findings(out, work, seen("/tmp/nvidia/nsight_systems/anything"))
    assert tree and "/tmp/nvidia/" in tree[0]["what"]
    service = capture.after_raised(H20, out, {}, work, seen("/tmp/logtail_check_point"))
    assert service["findings"] == [] and "not judged" in service["notices"][0]["what"]


def test_roots_new_entries_after_the_run_fail_only_when_they_are_the_collectors(
    tmp_path, monkeypatch
):
    """H20 (V1): root's own services write to /tmp all the time; those are said, not judged."""
    work = tmp_path / "work"
    out = work / "runs" / "run6"
    (out / capture.RAW_DIR / "tmp").mkdir(parents=True)
    after = {
        "/tmp/logtail_check_point": (1, False, 1),
        "/tmp/nsys-report-acf2.nsys-rep": (2, False, 1),
    }
    monkeypatch.setattr(capture, "root_entries", lambda skip, *a, **k: after)
    report = capture.after_raised(H20, out, {}, work)
    assert [f["path"] for f in report["findings"]] == ["/tmp/nsys-report-acf2.nsys-rep"]
    assert [n["path"] for n in report["notices"]] == ["/tmp/logtail_check_point"]


def test_what_the_caller_cannot_remove_is_said_when_no_one_else_can_reach_it(tmp_path):
    """Review 24, second recheck: left inside nsys's temporary directory, every level up to
    the work directory the caller's and 0700: a notice for root to delete it, left in place;
    a level others may enter: a finding."""
    work = tmp_path / "work"
    out = work / "runs" / "run6"
    raw = out / capture.RAW_DIR
    (raw / "tmp" / "session").mkdir(parents=True)
    for d in (work, work / "runs", out, raw, raw / "tmp"):
        d.chmod(0o700)
    (raw / "tmp" / "session" / "x.qdstrm").write_text("x")
    (raw / "tmp" / "session").chmod(0o555)  # as root's would be, to the caller
    try:
        found, kept = capture.remove_raw(H20, out, work)
        assert found == [] and len(kept) == 1 and "someone with root must delete" in kept[0]["what"]
        assert any(i["path"].endswith("x.qdstrm") for i in kept[0]["left"])
        assert all("no other user" in i["readable_by"] for i in kept[0]["left"])
        (work / "runs").chmod(0o755)
        found, kept = capture.remove_raw(H20, out, work)
        assert kept == [] and found and all(f["root_must_remove"] for f in found)
    finally:
        (raw / "tmp" / "session").chmod(0o755)
    assert capture.remove_raw(H20, out, work) == ([], []) and not raw.exists()


def test_the_watch_notes_roots_new_entries_once_with_their_values_searched(tmp_path):
    """Here the test's own uid stands for root, a tree of the test's for /tmp."""
    tree = tmp_path / "t"
    tree.mkdir()
    watch = capture.RaisedWatch(
        H20, tmp_path / "work", lambda p: (("A_KEY",), 3), 0.05, os.getuid()
    )
    watch.watched = ((str(tree), 1),)
    watch.before = capture.root_entries(tmp_path / "work", watch.watched, os.getuid())
    watch.start()
    (tree / "injection_config_0123abcd").write_text("x")
    (tree / "logtail_check_point").write_text("y")  # not the collector's: not read
    time.sleep(0.3)
    assert watch.stop() is None
    record = watch.seen[str(tree.resolve() / "injection_config_0123abcd")]
    assert record["values_held"] == ["A_KEY"] and record["values_checked"] == 3
    assert record["mode"] and record["regular"] and record["first_seen_s"] >= 0
    other = watch.seen[str(tree.resolve() / "logtail_check_point")]
    assert "values_held" not in other and "values" not in other


def test_the_wait_is_for_this_runs_processes_only(tmp_path):
    """Review 24, second and third rechecks: root's processes naming this run's raw directory,
    and the launcher's pid while it is that same process (start time) and raised (euid 0);
    not another user's sudo or nsys, not a pid reused since."""
    out = tmp_path / "runs" / "run6"
    raw = out / capture.RAW_DIR
    raw.mkdir(parents=True)
    (raw / capture.LAUNCH_FILE).write_text(json.dumps({"pid": 41, "pid_start": 777}))
    proc = tmp_path / "proc"

    def process(pid, uids, line, start=100):
        (proc / str(pid)).mkdir(parents=True, exist_ok=True)
        (proc / str(pid) / "status").write_text(f"Name:\tx\nUid:\t{uids}\n")
        (proc / str(pid) / "cmdline").write_bytes(line.replace(" ", "\0").encode())
        fields = ["S"] + ["0"] * 18 + [str(start)] + ["0"] * 5
        (proc / str(pid) / "stat").write_text(f"{pid} (a) name) " + " ".join(fields) + "\n")

    process(41, "1000\t0\t0\t0", "sudo -n x", start=777)  # the launcher, exec'd into sudo
    process(42, "0\t0\t0\t0", f"/opt/nsys profile --output={raw}/collect-1")
    process(43, "0\t0\t0\t0", "sudo -n /opt/nsys profile --output=/tmp/someone-else/raw/c-2")
    process(44, "1000\t1000\t1000\t1000", f"python {raw}")
    assert capture.process_start(41, proc) == 777
    found = capture.raised_processes(out, proc)
    assert [f.split()[0] for f in found] == ["41", "42"]
    process(41, "1000\t0\t0\t0", "sudo -n x", start=999)  # the pid, reused since
    assert [f.split()[0] for f in capture.raised_processes(out, proc)] == ["42"]
    process(41, "1000\t1000\t1000\t1000", "python y", start=777)  # not raised
    assert [f.split()[0] for f in capture.raised_processes(out, proc)] == ["42"]
    shutil.rmtree(proc / "42")
    assert capture.raised_processes(out, proc) == []


def test_without_the_kernels_protections_the_sudo_mode_is_not_offered(tools, monkeypatch):
    monkeypatch.setattr(Nvidia, "available", lambda self, mode, p, full=False: (True, "ready"))
    for value in ("0", "x"):
        Path(capture.PROTECTED[1]).write_text(value)
        protected = capture.protected_status(H20, False)  # readable here: no sudo
        ok, why = capture.available(H20, HardwareMode.SUDO, True, protected)
        assert not ok and "protected_regular" in why and "not offered" in why
    assert not (tools / "sudo_args.txt").exists()


def test_the_search_for_values_passes_by_what_it_cannot_read(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("x")
    secret.chmod(0)
    skipped: list[Path] = []
    try:
        assert runner.leaked([secret], {"A_TOKEN": "a-long-value-1"}, skipped) == ()
        assert skipped == [secret] or os.getuid() == 0
    finally:
        secret.chmod(0o600)
    assert runner.secret_count({"A_TOKEN": "a-long-value-1", "PLAIN": "x" * 20}) == 1
    assert runner.secret_count({}) == 0


def test_a_failed_raised_run_turns_the_sudo_mode_off_until_a_person_deletes_the_mark(tools):
    """Review 24: the mark, 0600 in the caller's own 0700 cache directory, per host; while
    it is there the sudo mode is not available and sudo is not asked; deleting it is how
    a person turns it back on."""
    finding = {"what": "x is new", "path": "/tmp/x", "root_must_remove": True}
    mark = capture.turn_sudo_off([finding])
    assert stat.S_IMODE(mark.stat().st_mode) == 0o600
    assert stat.S_IMODE(mark.parent.stat().st_mode) == 0o700
    assert Path(os.environ["XDG_CACHE_HOME"]) in mark.parents
    ok, why = capture.available(H20, HardwareMode.SUDO, True, ON)
    assert not ok and "off on this machine" in why and "/tmp/x" in why and str(mark) in why
    assert not (tools / "sudo_args.txt").exists()
    mark.unlink()
    assert capture.sudo_off() is None


def test_the_launcher_starts_no_sudo_when_its_one_check_refuses(tmp_path, tools, monkeypatch):
    """Review 23, third recheck: the summary's facts are the launcher's one check; refused:
    written down, and the launcher stops before sudo."""
    raw = tmp_path / "out" / capture.RAW_DIR
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(PermissionError, match="not there"):
        capture.launch(H20, HardwareMode.SUDO, False, raw, ["true"], full_sudo=True)
    facts = json.loads((raw.parent / capture.COLLECTOR_FILE).read_text())
    assert "not there" in facts["refused"] and not (tools / "sudo_args.txt").exists()


def test_the_protections_are_read_with_sudo_only_where_the_caller_cannot(tmp_path, monkeypatch):
    """Review 24, fourth recheck: /proc/sys/fs/protected_* are root's 0600; with full sudo they
    are read once with the description's sysctl, by its real path, checked like the collector:
    `sudo -n <sysctl> -n fs.protected_symlinks fs.protected_regular`, read only."""
    from weaveprof.platforms import nvidia

    # What needs no sudo is ready: only the protections are judged here.
    monkeypatch.setattr(Nvidia, "available", lambda self, mode, p, full=False: (True, "ready"))

    asked = []

    def sysctl(command):
        asked.append(command)
        return 0, "1\n2\n", ""

    monkeypatch.setattr(nvidia, "_sudo_sysctl", sysctl)
    readable = capture.protected_status(H20, True)
    assert readable["read_by"] == "/proc/sys/fs" and asked == []  # the caller could read them
    gone = tmp_path / "unreadable"  # stands for root's 0600: not there to this user
    monkeypatch.setattr(
        capture, "PROTECTED", (str(gone / "protected_symlinks"), str(gone / "protected_regular"))
    )
    unread = capture.protected_status(H20, False)
    assert unread["protected_symlinks"] is None and "root's 0600" in unread["why"] and asked == []
    ok, why = capture.available(H20, HardwareMode.SUDO, False, unread)
    assert not ok and "a normal user cannot read them" in why
    _, sysctl_file = _install(tmp_path)  # a stand-in, out of reach as the collector's is
    described = H20.model_copy(update={"sudo_sysctl": str(sysctl_file)})
    found = capture.protected_status(described, True)
    real = str(sysctl_file.resolve())
    assert asked == [["sudo", "-n", real, "-n", "fs.protected_symlinks", "fs.protected_regular"]]
    assert (found["protected_symlinks"], found["protected_regular"]) == (1, 2)
    assert found["read_by"] == f"sudo -n {real} -n"
    assert found["sysctl_path_checks_not_enforced"]  # the test's own file: recorded, said
    monkeypatch.setattr(nvidia, "_sudo_sysctl", lambda c: (1, "", "sudo: a password is required"))
    failed = capture.protected_status(described, True)
    assert failed["protected_regular"] is None and "a password is required" in failed["why"]
    zero = {"protected_symlinks": 0, "protected_regular": 1}
    ok, why = capture.available(described, HardwareMode.SUDO, True, zero)
    assert not ok and "not both on" in why
    none = described.model_copy(update={"sudo_sysctl": None})
    assert "names no sysctl" in capture.protected_status(none, True)["why"]
