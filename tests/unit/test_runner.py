"""The runner without a GPU: small programs stand in for the tested one."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

from weaveprof import runner
from weaveprof.formats.feedback import Rejected
from weaveprof.formats.run import RunSpec
from weaveprof.model import RunPlan

# What a tested process does with the helper's plan, in the smallest form:
# write a result where the plan says, and print what it was given.
PROGRAM = """
import json, os, sys
plan = json.load(open(os.environ["WEAVEPROF_RUNONCE"]))
out = os.path.join(plan["out_dir"], f"process-{os.getpid()}")
os.makedirs(out)
json.dump({"pid": os.getpid(), "calls": plan["calls"]}, open(os.path.join(out, "result.json"), "w"))
for name in sys.argv[1:]:
    print(name, "=", os.environ.get(name))
import weaveprof.runonce, weaveprof
print("helper at", os.path.dirname(weaveprof.runonce.__file__))
try:
    import weaveprof.formats
    print("engine importable")
except ImportError:
    print("engine not importable")
"""


@pytest.fixture
def copy(tmp_path):
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "kernel.cu").write_text("// the kernel\n")
    (inputs / "run_once.py").write_text(PROGRAM)
    (inputs / "probe.json").write_text("{}")
    (inputs / "run.json").write_text("{}")
    return runner.make_copy(source, inputs, tmp_path / "work", "orig")


def spec(**fields):
    fields.setdefault("run", (sys.executable, "run_once.py", "HOME", "SECRET_API_KEY", "CUDA_X"))
    return RunSpec.model_validate(fields)


def test_copy_holds_the_source_and_the_input_files_but_not_the_two_json(copy):
    assert sorted(p.name for p in copy.iterdir()) == ["kernel.cu", "run_once.py"]
    assert (copy.parent / runner.MARK).is_file()


def test_an_input_file_named_like_a_source_file_is_refused(tmp_path):
    source, inputs = tmp_path / "src", tmp_path / "in"
    source.mkdir()
    inputs.mkdir()
    (source / "helper.py").write_text("")
    (inputs / "helper.py").write_text("")
    with pytest.raises(Rejected) as caught:
        runner.make_copy(source, inputs, tmp_path / "work", "orig")
    (problem,) = caught.value.problems
    assert problem.measured == {"names": ["helper.py"]} and problem.who == "agent"


def test_an_input_directory_inside_the_source_is_refused(tmp_path):
    (tmp_path / "src" / "in").mkdir(parents=True)
    with pytest.raises(Rejected, match="inside the source"):
        runner.make_copy(tmp_path / "src", tmp_path / "src" / "in", tmp_path / "work", "orig")


def test_build_runs_in_order_stops_at_the_first_failure_and_logs(copy):
    log = copy.parent / "build.log"
    status = runner.build(copy, spec(build=["echo one > a", "exit 3", "echo never > b"]), log)
    assert status == 3 and (copy / "a").exists() and not (copy / "b").exists()
    text = log.read_text()
    assert (
        "$ echo one > a" in text
        and "[exit status 3]" in text
        and "never" not in text.split("$")[-1]
    )


def test_the_program_gets_the_allow_list_not_the_login_environment(copy, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "sk-not-for-the-program-1234")
    monkeypatch.setenv("CUDA_X", "visible")
    outcome = runner.run(
        copy, spec(env={"MINE": "1"}), RunPlan(calls=3), [], {}, copy.parent / "r1"
    )
    text = outcome.log.read_text()
    assert "SECRET_API_KEY = None" in text and "CUDA_X = visible" in text
    assert f"HOME = {copy.parent / 'home-orig'}" in text
    assert "engine not importable" in text
    assert f"helper at {copy.parent / 'helper' / 'weaveprof' / 'runonce'}" in text
    assert outcome.leaked == () and outcome.exit_code == 0 and outcome.started


def test_the_plan_is_written_and_each_process_result_collected(copy):
    plan = RunPlan(calls=19, save_outputs=(4, 5), record_call=4, buffer_bytes=64)
    outcome = runner.run(copy, spec(), plan, [], {}, copy.parent / "r2")
    written = json.loads((copy.parent / "r2" / "plan.json").read_text())
    assert written["calls"] == 19 and written["save_outputs"] == [4, 5]
    assert written["lib_dir"] == str(copy.parent / "lib")
    assert [p["calls"] for p in outcome.processes] == [19]


def test_time_waiting_in_wrap_does_not_count_against_the_timeout(copy):
    wrap = ["/bin/sh", "-c", 'sleep 2; exec "$@"', "lock"]
    outcome = runner.run(
        copy, spec(wrap=wrap, timeout_s=1), RunPlan(calls=1), [], {}, copy.parent / "r3"
    )
    assert not outcome.timed_out and outcome.exit_code == 0
    assert outcome.queued_s >= 2 and outcome.ran_s < 2


def test_a_program_past_its_timeout_is_stopped_with_its_children(copy):
    (copy / "slow.py").write_text(
        "import subprocess, time\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        "open('child.pid', 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    started = time.time()
    outcome = runner.run(
        copy,
        spec(run=(sys.executable, "slow.py"), timeout_s=1),
        RunPlan(calls=1),
        [],
        {},
        copy.parent / "r4",
    )
    assert outcome.timed_out and outcome.exit_code is None and time.time() - started < 15
    child = int((copy / "child.pid").read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_a_wrap_that_ends_before_the_program_starts_is_reported(copy):
    outcome = runner.run(
        copy, spec(wrap=["/bin/sh", "-c", "exit 125"]), RunPlan(calls=1), [], {}, copy.parent / "r5"
    )
    assert not outcome.started and outcome.exit_code == 125 and outcome.processes == ()


def test_a_secret_that_reaches_the_files_is_named_but_not_shown(copy, monkeypatch):
    monkeypatch.setenv("WEAVEPROF_API_KEY", "abcdef123456")
    outcome = runner.run(
        copy,
        spec(env={"PASSED_ON": "abcdef123456"}, run=(sys.executable, "run_once.py", "PASSED_ON")),
        RunPlan(calls=1),
        [],
        {},
        copy.parent / "r6",
    )
    assert outcome.leaked == ("WEAVEPROF_API_KEY",)


def test_clean_removes_only_a_working_directory_of_the_engine(copy, tmp_path):
    with pytest.raises(ValueError):
        runner.clean(tmp_path / "src")
    runner.clean(copy.parent)
    assert not copy.parent.exists() and (tmp_path / "src" / "kernel.cu").exists()


def test_the_allow_list_takes_vendor_prefixes_and_exact_names():
    assert runner._allowed("PATH") and runner._allowed("CUDA_VISIBLE_DEVICES")
    assert not runner._allowed("PATHS") and not runner._allowed("DASHSCOPE_API_KEY")
    assert not runner._allowed("HOME")


def test_the_helper_directory_holds_only_the_helper(copy):
    helper = runner._helper(copy.parent)
    files = sorted(str(p.relative_to(helper)) for p in helper.rglob("*") if p.is_file())
    assert files == [
        "weaveprof/__init__.py",
        "weaveprof/runonce/__init__.py",
        "weaveprof/runonce/wp_runonce.c",
    ]
    assert (
        Path(helper, "weaveprof", "runonce", "wp_runonce.c").read_bytes()
        == (Path(runner.weaveprof.__file__).parent / "runonce" / "wp_runonce.c").read_bytes()
    )
