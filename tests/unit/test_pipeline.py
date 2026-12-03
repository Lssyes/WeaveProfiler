"""The pipeline without a GPU: a small program stands in for the tested one.

It does what the helper and the recorder would: it reads the run's plan, writes
result.json with call times and the saved outputs, and, in the instrumented
copy, the record buffer (the counting build's headers, or the final build's
records, from the constants the injector wrote into the copy). The compiled
kernel is given (no disassembler here); there is no collector trace.
"""

import hashlib
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from weaveprof import checks, pipeline
from weaveprof.formats import records
from weaveprof.formats.vocab import Action, Check, ExitCode, HardwareMode
from weaveprof.model import Instance
from weaveprof.platforms.nvidia import Nvidia

REAL_AVAILABLE = pipeline.capture.available  # before any test's stand-in

SOURCE = """\
__global__ void k(float* x) {
    int i = threadIdx.x;
    x[i] = 1.0f;
    x[i] += 2.0f;
}
"""

# What the helper and the recorder would leave. Two warps (64 threads, one CTA);
# each records its anchors and one execution of the region (probes 1 and 2).
PROGRAM = r"""
import json, os, re, struct, sys
plan = json.load(open(os.environ["WEAVEPROF_RUNONCE"]))
out = os.path.join(plan["out_dir"], f"process-{os.getpid()}")
os.makedirs(out)
source = open("k.cu").read()
instrumented = "WP_NSEGMENTS" in source
inst_us = float(os.environ.get("INST_US", "102"))
result = {"pid": os.getpid(), "device": {"ordinal": 0, "uuid": "u0"}, "outputs": {},
          "uid": os.getuid() + int(os.environ.get("UID_SHIFT", "0")), "euid": os.geteuid(),
          "call_us": [500.0] * 3 + [inst_us if instrumented else 100.0] * (plan["calls"] - 3)}
for call in plan.get("save_outputs") or ():
    file = f"x.{call}.bin"
    open(os.path.join(out, file), "wb").write(struct.pack("<4f", 3, 3, 3, 3))
    result["outputs"][str(call)] = {"x": {"file": file, "dtype": "<f4", "shape": [4], "bytes": 16}}
if plan.get("record_call"):
    n = int(re.search(r"#define WP_NSEGMENTS (\d+)u", source).group(1))
    log2 = re.search(r"#define WP_SEGMENT_LOG2 (\d+)", source)
    log2 = int(log2.group(1)) if log2 else 0
    seg = 16 << log2
    buf = bytearray(n * seg + 28)
    for w in range(2):
        base = w * seg
        struct.pack_into("<4I", buf, base, 2, 7, 1, 0)  # closed, 7 records, 1 launch, 0 lost
        if log2:
            t0, c0 = 1_000_000 + 10 * w, 5000
            rows = [(t0, 0x40000000, 3), (c0, 0x10000000, 0), (c0 + 100, BEGIN, 0),
                    (c0 + 600, END, 0), (t0 + 2000, 0x08000000, 3), (c0 + 1000, 0x10000000, 0)]
            for i, (clock, tag, aux) in enumerate(rows, start=1):
                struct.pack_into("<QII", buf, base + 16 * i, clock, tag, aux)
    struct.pack_into("<7I", buf, n * seg, 1, 1, 1, 64, 1, 1, 0)
    open(os.path.join(out, "records.bin"), "wb").write(bytes(buf))
    result["records"] = {"file": "records.bin"}
json.dump(result, open(os.path.join(out, "result.json"), "w"))
"""


@pytest.fixture
def call(tmp_path, monkeypatch):
    """Source, inputs and artifact directory; the compiled kernel is given."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "k.cu").write_text(SOURCE)
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()
    probe = {
        "kernel": "k",
        "sources": {"k.cu": f"sha256:{digest}"},
        "regions": [{"name": "work", "file": "k.cu", "lines": [3, 4]}],
    }
    (inputs / "probe.json").write_text(json.dumps(probe))
    run = {"build": ["true"], "run": [sys.executable, "run_once.py"]}
    (inputs / "run.json").write_text(json.dumps(run))
    tags = {}

    def given(original, instrumented, plan, platform):
        ids = [s.id | (0 if s.before else records.TAG_END) for s in plan.sites]
        tags["ids"] = ids
        name = "_Z1kPf"
        orig = Instance(Path("k.o"), name, "sm_90a", 32, 0, {"HGMMA": 0}, frozenset())
        inst = Instance(Path("k.o"), name, "sm_90a", 32, 0, {}, frozenset(ids))
        return orig, inst

    monkeypatch.setattr(checks, "compiled_kernel", given)
    monkeypatch.setattr(pipeline.capture, "available", lambda *a: (False, "no collector here"))
    monkeypatch.setattr(pipeline, "DEFAULT_RUNS", tmp_path / "runs")

    def write_program(begin, end):
        text = PROGRAM.replace("BEGIN", str(begin)).replace("END", str(end))
        (inputs / "run_once.py").write_text(text)

    # The plan's probe ids, as the injector numbers them: 1 before line 3, 2 after line 4.
    write_program(1, 2 | records.TAG_END)
    return source, inputs, tmp_path / "out", write_program


def test_a_call_runs_through_to_summary_figure_and_kept_records(call):
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.error is None, result.error
    assert result.code == ExitCode.PASS and result.read == "summary.json"
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["checks"]) == {c.value for c in list(Check)[3:]}
    assert all(c["pass"] for c in summary["checks"].values()), summary["checks"]
    assert summary["time"]["overhead_pct"] == {"kernel": None, "call": 2.0, "basis": "call"}
    assert summary["kernel"]["grid"] == [1, 1, 1] and summary["kernel"]["warps_per_cta"] == 2
    assert summary["not_done"] == list(pipeline.NOT_DONE) and summary["flags"] == []
    assert summary["env"]["gpus_used"] == [{"uuid": "u0", "pci_bus": None}]
    assert summary["env"]["gpus_by_run"] == {str(n): ["u0"] for n in range(1, 7)}
    assert any("no collector trace" in n for n in summary["notices"])
    for name in ("overview.png", "records.bin", "injected.diff", "input/probe.json"):
        assert (out / name).is_file(), name
    assert not (out / "feedback.json").exists()
    logs = sorted(p.name for p in (out / "logs").iterdir())
    assert "run6-record.log" in logs and "build-inst-final.log" in logs
    assert set(result.files) >= {"summary.json", "overview.png", "records.bin"}


def test_the_working_directory_is_removed_and_nothing_lands_outside(call, tmp_path):
    source, inputs, out, _ = call
    before = set(Path(pipeline.tempfile.gettempdir()).glob("weaveprof-*"))
    pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert set(Path(pipeline.tempfile.gettempdir()).glob("weaveprof-*")) == before
    assert not list(out.rglob("raw")) and not list(out.rglob("process-*"))


def test_an_original_that_does_not_build_is_the_agents_to_fix(call):
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"build": ["echo broken >&2; exit 2"]}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who, result.read) == (
        ExitCode.AGENT_CAN_FIX,
        "agent",
        "feedback.json",
    )
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert (problem["check"], problem["action"]) == (Check.BUILD.value, Action.FIX_BUILD.value)
    assert "broken" in problem["measured"]["log_tail"]
    assert not (out / "summary.json").exists()


def test_a_build_command_not_found_is_the_users(call):
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"build": ["no-such-tool-anywhere"]}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")


def test_overhead_beyond_the_limit_fails_with_feedback_and_keeps_no_records(call, monkeypatch):
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"INST_US": "130"}}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.AGENT_CAN_FIX and result.failed == (Check.OVERHEAD,)
    feedback = json.loads((out / "feedback.json").read_text())
    assert feedback["problems"][0]["check"] == "overhead" and feedback["next"]
    assert (out / "summary.json").exists() and (out / "overview.png").exists()
    assert not (out / "records.bin").exists()


def test_hardware_asked_for_and_not_possible_runs_through_and_ends_with_code_2(call, monkeypatch):
    """UI 3.4 (PR 14, decided): no silent downgrade, and no early stop either: the
    software timeline, the checks, the figure and the summary are all there, they say
    why there are no curves, and the code says the hardware is missing (who: user)."""
    source, inputs, out, _ = call
    why = "sudo -n may not run nsys here"

    def available(platform, mode, full_sudo=False):  # for sudo: not allowed
        return False, why if mode == HardwareMode.SUDO else "no collector here"

    monkeypatch.setattr(pipeline.capture, "available", available)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    assert Check.ENVIRONMENT in result.failed
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert problem["check"] == "environment" and why in problem["what"]
    summary = json.loads((out / "summary.json").read_text())
    # Not available: the protections were not read at all (review 24, fifth recheck).
    assert summary["env"]["hardware"] == {"mode": "sudo", "refused": why}
    assert summary["per_gpu"][0]["hardware"] == {"available": False, "why": f"not collected: {why}"}
    assert all(c["pass"] for c in summary["checks"].values())
    assert (out / "overview.png").exists() and not (out / "records.bin").exists()


def test_hardware_off_says_so_and_changes_nothing(call):
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    hardware = json.loads((out / "summary.json").read_text())["per_gpu"][0]["hardware"]
    assert result.code == ExitCode.PASS
    assert hardware == {"available": False, "why": "not asked for (hardware off)"}


def test_a_program_that_did_not_run_as_the_caller_is_refused(call):
    """With the collector raised, the program must still be the caller (PR 14)."""
    source, inputs, out, _ = call
    run = json.loads((inputs / "run.json").read_text())
    (inputs / "run.json").write_text(json.dumps(run | {"env": {"UID_SHIFT": "1"}}))
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert problem["check"] == "environment" and "not as the caller" in problem["what"]
    assert not (out / "records.bin").exists()


def test_collected_hardware_is_placed_on_the_records_and_weighted_by_region(call, monkeypatch):
    """Run 6 with hardware: the samples come back with the trace (here made up: no
    collector), are placed on the records' axis, summarised per GPU and per region,
    and drawn; the call passes. The stand-in's warps run 0-2010 ns after the first."""
    import numpy as np

    from weaveprof.model import CaptureData, HardwareData

    source, inputs, out, _ = call
    monkeypatch.setattr(
        pipeline.capture, "available", lambda platform, mode, full=False: (True, "here")
    )
    real_run = pipeline._Call._run

    def run(self, copy, spec, plan, name, platform, traced, original, mode=HardwareMode.OFF):
        processes, _ = real_run(self, copy, spec, plan, name, platform, False, original)
        if mode == HardwareMode.OFF:
            return processes, None
        (process,) = processes.values()
        k0 = 7_000_000
        kernels = np.zeros(
            1,
            [("pid", "<i8"), ("device", "<i8"), ("start", "<i8"), ("end", "<i8"), ("name", "<i8")],
        )
        kernels[0] = (process.result["pid"], 0, k0, k0 + 2010, 0)
        samples = np.zeros(21, [("time", "<i8"), ("tensor_active_pct", "<f8")])
        samples["time"] = k0 + np.arange(21) * 100
        samples["tensor_active_pct"] = 70.0
        hw = HardwareData("made up, 10 MHz", 10_000_000, {3: samples}, {3: "u0"}, ())
        return processes, CaptureData("made up", "3", kernels, ("k",), ("_Z1kPf",), hw)

    monkeypatch.setattr(pipeline._Call, "_run", run)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.PASS, json.loads((out / "feedback.json").read_text())
    gpu = json.loads((out / "summary.json").read_text())["per_gpu"][0]
    hardware = gpu["hardware"]
    assert hardware["available"] and hardware["alignment_error_pct"] == 0.0
    assert hardware["samples_in_window"] == 21
    assert hardware["curves"] == {"tensor_active_pct": {"mean": 70.0, "peak": 70.0}}
    (phase,) = gpu["phases"]
    assert phase["hardware"] == {"tensor_active_pct": 70.0}
    assert (out / "overview.png").exists()


def test_a_bad_probe_json_is_reported_and_the_default_directory_used(call, tmp_path):
    source, inputs, _, _ = call
    (inputs / "probe.json").write_text("{")
    result = pipeline.profile(source, inputs, HardwareMode.OFF, None)
    assert result.code == ExitCode.AGENT_CAN_FIX
    assert Path(result.out).parent == tmp_path / "runs"
    assert Path(result.out).name.startswith("profile-")


def test_the_engines_own_failure_is_code_3_never_raised(call, monkeypatch):
    source, inputs, out, _ = call

    def broken(*args):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(pipeline.decode, "read_timeline", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL and "disk on fire" in result.error
    feedback = json.loads((out / "feedback.json").read_text())  # also said in the directory
    assert feedback["code"] == 3 and "disk on fire" in feedback["problems"][0]["what"]


def test_clean_empties_the_default_directory_only(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "a").mkdir(parents=True)
    (runs / "a" / "summary.json").write_text("x" * 10)
    (runs / "b.txt").write_text("y" * 5)
    monkeypatch.setattr(pipeline, "DEFAULT_RUNS", runs)
    assert pipeline.clean() == 15 and runs.is_dir() and not list(runs.iterdir())


def test_gpus_used_lists_each_physical_gpu_once_and_each_runs_gpus(tmp_path):
    """H20, MegaMoE (PR 12b): the lock gave some runs GPUs 7E, C6, 09, 7F and others
    C6, 09, 7F, A3, so C6 was label 0 in one run and label 1 in another. Each GPU once,
    without an ordinal; each run's GPUs in label order; and that the runs differed
    (review 21)."""

    def run(*buses):
        return {
            str(i): checks.Process(tmp_path, {"device": {"ordinal": i, "uuid": b, "pci_bus": b}})
            for i, b in enumerate(buses)
        }

    cards, by_run, moved = pipeline._gpus_used({1: run("7E", "C6"), 4: run("C6", "A3")})
    assert moved
    assert cards == [{"uuid": b, "pci_bus": b} for b in ("7E", "A3", "C6")]  # 3 GPUs, not 4
    assert by_run == {"1": ["7E", "C6"], "4": ["C6", "A3"]}
    _, _, moved = pipeline._gpus_used({1: run("C6", "09"), 4: run("C6", "09")})
    assert not moved


def test_a_secret_the_program_prints_never_stays_in_the_artifacts(call, monkeypatch):
    """Review 21 item 1 (initial intent 25): the program prints a value of one of the
    tool's secret-like variables into its log. The log tails kept in logs/ have it
    replaced by the name; a reminder names it in feedback.json (`who: user`) and in
    the notices. The measurement passed and still does: masking is not a verdict
    (review 21 recheck)."""
    source, inputs, out, _ = call
    value = "s3cr3t-v4lue-0123456789"
    monkeypatch.setenv("SOME_API_KEY", value)
    program = (inputs / "run_once.py").read_text()
    (inputs / "run_once.py").write_text(f"print('the key is {value}')\n" + program)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert (result.code, result.who, result.read) == (ExitCode.PASS, None, "summary.json")
    kept = [p for p in out.rglob("*") if p.is_file() and p.suffix != ".bin"]
    assert not any(value.encode() in p.read_bytes() for p in kept)
    assert "[SOME_API_KEY removed]" in (out / "logs" / "run1-orig.log").read_text()
    feedback = json.loads((out / "feedback.json").read_text())
    (problem,) = feedback["problems"]
    assert feedback["code"] == ExitCode.PASS
    assert (problem["check"], problem["who"]) == ("environment", "user")
    assert problem["measured"]["names"] == ["SOME_API_KEY"]
    assert "logs/run1-orig.log" in problem["measured"]["files"]
    assert value not in (out / "feedback.json").read_text()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["code"] == ExitCode.PASS
    assert any("SOME_API_KEY" in n and "not affected" in n for n in summary["notices"])


def test_the_engines_own_error_text_is_masked_too(call, monkeypatch):
    source, inputs, out, _ = call
    value = "an0ther-s3cret-value"
    monkeypatch.setenv("OTHER_TOKEN", value)

    def broken(*args):
        raise RuntimeError(f"could not open {value}")

    monkeypatch.setattr(pipeline.decode, "read_timeline", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.INTERNAL and "[OTHER_TOKEN removed]" in result.error
    assert value not in (out / "feedback.json").read_text()


def test_a_callers_existing_directory_keeps_its_permissions(call):
    """Review 21: an empty directory the caller gave is used as it is; one that holds
    files gets a new directory inside it."""
    source, inputs, out, _ = call
    out.mkdir()
    out.chmod(0o755)
    pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (out / "feedback.json").exists() and (out.stat().st_mode & 0o777) == 0o755
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert Path(result.out).parent == out and Path(result.out).name.startswith("k-")


def test_a_figure_that_cannot_be_drawn_leaves_the_summary(call, monkeypatch):
    source, inputs, out, _ = call

    def broken(*args, **kwargs):
        raise MemoryError("no room for the picture")

    monkeypatch.setattr(pipeline.figure, "write", broken)
    result = pipeline.profile(source, inputs, HardwareMode.OFF, out)
    assert result.code == ExitCode.PASS
    notices = json.loads((out / "summary.json").read_text())["notices"]
    assert any("figure could not be drawn" in n for n in notices)


def test_the_leak_notices_say_where_once_for_all_runs():
    """Review 21 §3: one sentence for the reports, with the reason; another for the
    program's own files; names only."""
    leaks = {"run1-orig": (("A_KEY", "B_TOKEN"), ()), "run3-inst": (("A_KEY",), ("A_KEY",))}
    report, own = pipeline._leak_notices(leaks)
    assert "run1-orig, run3-inst" in report and "['A_KEY', 'B_TOKEN']" in report
    assert "other processes" in report and "deleted" in report
    assert "run3-inst" in own and "run1-orig" not in own and "masked" in own
    assert pipeline._leak_notices({}) == []


def _sudo_available(monkeypatch):
    """The sudo mode as available here (no trace for the timed runs), through the engine's
    own `capture.available`, so that the off mark counts."""
    monkeypatch.setattr(pipeline.capture, "available", REAL_AVAILABLE)
    monkeypatch.setattr(
        Nvidia, "available", lambda self, mode, p, full=False: (mode != HardwareMode.OFF, "x")
    )
    monkeypatch.setattr(pipeline.capture, "RaisedWatch", _Watch)
    monkeypatch.setattr(pipeline.capture, "wait_raised", lambda out_dir: [])


class _Watch:
    """Stands in for the watch while a raised run lasts: saw nothing (`seen` set by a test)."""

    seen: dict = {}

    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        return self

    def stop(self):
        return None


def test_a_raised_run_that_fails_its_checks_ends_with_code_2_and_turns_sudo_off(call, monkeypatch):
    """Review 24: what the checks after run 6 find (here: nsys said it put its report
    somewhere else than --output's). Run 6 is done again without hardware; the call says
    what was found (code 2, who: user); and the sudo mode is off on this machine: the next
    call does not ask sudo at all. Root's new file under /tmp is only said (14b)."""
    source, inputs, out, _ = call
    stray = "/tmp/nsys-report-acf2.nsys-rep"
    scans = iter([{}, {stray: (7, False, 1)}])
    asked = []
    _sudo_available(monkeypatch)
    monkeypatch.setattr(pipeline.capture, "full_sudo", lambda p: asked.append(1) or True)
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    monkeypatch.setattr(pipeline.capture, "root_entries", lambda skip, *a, **k: next(scans))
    real_after = pipeline.capture.after_raised

    def after_raised(*args):
        report = real_after(*args)
        wrote = {"what": f"nsys generated ['{stray}'], not the run's alone", "path": stray}
        return report | {"findings": [wrote | {"root_must_remove": True}]}

    monkeypatch.setattr(pipeline.capture, "after_raised", after_raised)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user") and asked == [1]
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert problem["check"] == "environment" and "nsys generated" in problem["what"]
    assert "Someone with root must remove" in problem["what"]
    mark = Path(problem["measured"]["sudo_off_mark"])
    assert mark.exists() and stray in mark.read_text()
    assert [f["path"] for f in problem["measured"]["raised_run"]] == [stray]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["per_gpu"][0]["hardware"]["available"] is False
    again = pipeline.profile(source, inputs, HardwareMode.SUDO, out.parent / "again")
    assert again.code == ExitCode.STOP and asked == [1]  # off: sudo not asked
    (problem,) = json.loads((out.parent / "again" / "feedback.json").read_text())["problems"]
    assert "off on this machine" in problem["what"] and str(mark) in problem["what"]


def test_a_raised_run_that_passes_its_checks_leaves_no_mark(call, monkeypatch):
    source, inputs, out, _ = call
    _sudo_available(monkeypatch)
    monkeypatch.setattr(pipeline.capture, "full_sudo", lambda p: True)
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    monkeypatch.setattr(pipeline.capture, "root_entries", lambda skip, *a, **k: {})
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    hardware = json.loads((out / "summary.json").read_text())["per_gpu"][0]["hardware"]
    assert result.code == ExitCode.STOP and "holds no GPU metrics" in hardware["why"]
    assert pipeline.capture.sudo_off() is None


def test_a_raised_collector_that_outlives_its_run_keeps_the_directory_and_ends_with_code_2(
    call, monkeypatch
):
    """Review 24 recheck: root's processes of the run still there after the wait: nothing is
    checked or removed under them (the collector could still write), the working directory is
    kept, the sudo mode is turned off."""
    source, inputs, out, _ = call
    _sudo_available(monkeypatch)
    monkeypatch.setattr(pipeline.capture, "full_sudo", lambda p: True)
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    monkeypatch.setattr(pipeline.capture, "root_entries", lambda skip, *a, **k: {})
    monkeypatch.setattr(pipeline.capture, "wait_raised", lambda out_dir: ["4242 nsys --output=x"])
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert "still running" in problem["what"] and "is kept" in problem["what"]
    kept = Path(problem["measured"]["raised_run"][0]["path"])
    assert kept.is_dir() and pipeline.capture.sudo_off() is not None
    shutil.rmtree(kept)


def test_a_raised_run_that_passes_says_what_it_checked(call, monkeypatch):
    """env.hardware.checks_after_run: passed, and what was only noted (14b): root's files the
    watch saw, with the values found in them, root's new entries after the run, a watch that
    failed, protections that are off."""
    source, inputs, out, _ = call
    _sudo_available(monkeypatch)
    monkeypatch.setattr(pipeline.capture, "full_sudo", lambda p: True)
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    stray = "/tmp/nsys-report-acf2.nsys-rep"
    scans = iter([{}, {stray: (7, False, 1)}])
    monkeypatch.setattr(pipeline.capture, "root_entries", lambda skip, *a, **k: next(scans))
    monkeypatch.setattr(_Watch, "stop", lambda self: "OSError: the watch broke")
    Path(pipeline.capture.PROTECTED[1]).write_text("0\n")
    config = "/tmp/injection_config_0123abcd"
    record = {"path": config, "kind": "file", "regular": True, "uid": 0, "mode": "666"}
    record |= {"first_seen_s": 0.5, "values_held": ["SOME_API_KEY"], "values_checked": 5}
    service = {"path": "/tmp/logtail_check_point", "kind": "file", "regular": True, "uid": 0}
    service |= {"mode": "644", "first_seen_s": 1.0}
    monkeypatch.setattr(_Watch, "seen", {config: record, service["path"]: service})
    pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    summary = json.loads((out / "summary.json").read_text())
    checks = summary["env"]["hardware"]["checks_after_run"]
    assert checks["passed"] and checks["findings"] == [] and len(checks["noted"]) == 3
    assert "held the values of ['SOME_API_KEY']" in checks["noted"][0]
    for said in ("logtail_check_point", stray, "the watch broke", "fs.protected_regular is 0"):
        assert any(said in n for n in summary["notices"])
    assert summary["env"]["hardware"]["fs_protected"]["protected_regular"] == 0
    assert pipeline.capture.sudo_off() is None


def test_a_raised_run_whose_runner_fails_is_still_checked_and_turns_sudo_off(call, monkeypatch):
    """Review 24, third recheck: an exception from the run itself is one more finding; the
    checks, the removal and the off mark still follow (code 2, not 3)."""
    source, inputs, out, _ = call
    _sudo_available(monkeypatch)
    monkeypatch.setattr(pipeline.capture, "full_sudo", lambda p: True)
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    monkeypatch.setattr(pipeline.capture, "root_entries", lambda skip, *a, **k: {})
    real_run = pipeline.runner.run

    def run(copy, spec, plan, prefix, extra, out_dir):
        if out_dir.name == "run6-record":
            raise OSError("the runner broke")
        return real_run(copy, spec, plan, prefix, extra, out_dir)

    monkeypatch.setattr(pipeline.runner, "run", run)
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert (result.code, result.who) == (ExitCode.STOP, "user")
    (problem,) = json.loads((out / "feedback.json").read_text())["problems"]
    assert "the run itself failed: OSError: the runner broke" in problem["what"]
    assert pipeline.capture.sudo_off() is not None


def test_a_listed_full_sudo_is_reused_when_given_and_said(call, monkeypatch):
    """Review 24, fourth recheck: an answer of `sudo -n -l` already asked is passed in
    explicitly; it is not asked again, and the summary says whose answer it reused."""
    source, inputs, out, _ = call
    _sudo_available(monkeypatch)
    asked = []
    monkeypatch.setattr(pipeline.capture, "full_sudo", lambda p: asked.append(1) or True)
    monkeypatch.setattr(pipeline.capture, "command_prefix", lambda *a, **k: [])
    monkeypatch.setattr(pipeline.capture, "root_entries", lambda skip, *a, **k: {})
    when = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")
    pipeline.profile(source, inputs, HardwareMode.SUDO, out, known_full_sudo=(True, when))
    summary = json.loads((out / "summary.json").read_text())
    assert asked == [] and summary["env"]["hardware"]["full_sudo_from"] == when
    assert any(f"the result of {when} is reused: full" in n for n in summary["notices"])
    assert summary["env"]["hardware"]["fs_protected"]["read_by"] == "/proc/sys/fs"


@pytest.mark.parametrize(
    ("when", "said"),
    [
        ("yesterday", "not an ISO 8601 time"),
        ("2026-12-03 02:13:02", "needs offsets"),
        ("2020-01-01T00:00:00+00:00", "must be from the last day"),
        ("2999-01-01T00:00:00+00:00", "must be from the last day"),
        ("a/b/c", "not a time or a <start>/<end> range"),
    ],
)
def test_a_reused_sudo_answer_must_say_when_and_be_recent(call, when, said):
    """Review 24, fifth recheck: for a person's own driver only; a time with its offset, or a
    range, the latest at most a day ago; anything else fails the call (code 3)."""
    source, inputs, out, _ = call
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out, known_full_sudo=(True, when))
    assert result.code == ExitCode.INTERNAL and said in result.error


def test_a_reused_sudo_answer_may_be_a_range(call, monkeypatch):
    source, inputs, out, _ = call
    now = datetime.now(timezone.utc)
    when = f"{(now - timedelta(minutes=3)).isoformat()}/{(now - timedelta(minutes=1)).isoformat()}"
    pipeline._reused_when(when)  # no error
    with pytest.raises(ValueError, match="start before end"):
        pipeline._reused_when(f"{now.isoformat()}/{(now - timedelta(minutes=1)).isoformat()}")


def test_the_protections_are_read_only_when_nothing_else_stands_in_the_way(call, monkeypatch):
    """Review 24, fifth recheck: what needs no sudo is checked first; when it says no, the
    protections are not read (no sudo sysctl spent). They are only recorded (14b)."""
    source, inputs, out, _ = call
    monkeypatch.setattr(pipeline.capture, "available", REAL_AVAILABLE)
    monkeypatch.setattr(pipeline.capture, "full_sudo", lambda p: True)
    read = []
    monkeypatch.setattr(pipeline.capture, "protected_status", lambda p, f: read.append(1) or {})
    monkeypatch.setattr(Nvidia, "available", lambda self, mode, p, full=False: (False, "no nsys"))
    result = pipeline.profile(source, inputs, HardwareMode.SUDO, out)
    assert result.code == ExitCode.STOP and read == []
