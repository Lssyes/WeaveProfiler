"""The runner without a GPU: small programs stand in for the tested one."""

import json
import os
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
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


# --- review-14 ------------------------------------------------------------------


def test_a_vendor_variable_named_like_a_secret_stays_out(copy, monkeypatch):
    """NVIDIA_API_KEY (NGC, NIM) matches the vendor prefix; a secret's name wins."""
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-not-for-the-program")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")
    names = ("NVIDIA_API_KEY", "NVIDIA_VISIBLE_DEVICES")
    outcome = runner.run(
        copy,
        spec(run=(sys.executable, "run_once.py", *names)),
        RunPlan(calls=1),
        [],
        {},
        copy.parent / "k1",
    )
    text = outcome.log.read_text()
    assert "NVIDIA_API_KEY = None" in text and "NVIDIA_VISIBLE_DEVICES = all" in text
    log = copy.parent / "k1.log"
    assert runner.build(copy, spec(build=['echo "key=[$NVIDIA_API_KEY]"']), log) == 0
    assert "key=[]" in log.read_text()


@contextmanager
def stdin_holding(data: bytes):
    """The engine's standard input as it is behind MCP: a pipe with a message in it."""
    read, write = os.pipe()
    os.write(write, data)
    os.close(write)
    saved = os.dup(0)
    os.dup2(read, 0)
    os.close(read)
    try:
        yield
    finally:
        os.dup2(saved, 0)
        os.close(saved)


def test_build_and_program_do_not_read_the_engines_standard_input(copy):
    with stdin_holding(b'{"jsonrpc": "2.0"}\n'):
        runner.build(copy, spec(build=["cat > from_build.txt"]), copy.parent / "b.log")
    with stdin_holding(b'{"jsonrpc": "2.0"}\n'):
        runner.run(
            copy,
            spec(run=("/bin/sh", "-c", "cat > from_run.txt")),
            RunPlan(calls=1),
            [],
            {},
            copy.parent / "s1",
        )
    assert (copy / "from_build.txt").read_bytes() == b""
    assert (copy / "from_run.txt").read_bytes() == b""


def gone(group: int, within: float = 3.0) -> bool:
    """Whether a process group has no process left, waiting a little for it."""
    deadline = time.time() + within
    while time.time() < deadline:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_a_program_in_its_own_group_that_ignores_sigterm_is_killed_after_its_timeout(
    copy, monkeypatch
):
    """A lock's `timeout` may put the program in a group of its own; `wrap`
    ending on SIGTERM does not mean the program did."""
    monkeypatch.setattr(runner, "_GRACE_S", 1)
    wrap = [
        sys.executable,
        "-c",
        "import subprocess, sys; subprocess.Popen(sys.argv[1:], start_new_session=True).wait()",
    ]
    out = copy.parent / "t1"
    try:
        outcome = runner.run(
            copy,
            spec(wrap=wrap, run=("/bin/sh", "-c", "trap '' TERM; sleep 60"), timeout_s=1),
            RunPlan(calls=1),
            [],
            {},
            out,
        )
        program = int((out / "started").read_text())
        assert outcome.timed_out and gone(program)
    finally:
        if (out / "started").exists():
            try:
                os.killpg(int((out / "started").read_text()), 9)
            except ProcessLookupError:
                pass


def test_what_the_program_left_running_is_killed_when_the_run_ends(copy):
    try:
        outcome = runner.run(
            copy,
            spec(run=("/bin/sh", "-c", "sleep 60 & echo $! > child.pid")),
            RunPlan(calls=1),
            [],
            {},
            copy.parent / "t2",
        )
        child = int((copy / "child.pid").read_text())
        assert outcome.exit_code == 0
        deadline = time.time() + 3
        while time.time() < deadline:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        with pytest.raises(ProcessLookupError):
            os.kill(child, 0)
    finally:
        if (copy / "child.pid").exists():
            try:
                os.kill(int((copy / "child.pid").read_text()), 9)
            except ProcessLookupError:
                pass


def test_a_directory_the_engine_did_not_make_is_never_marked(tmp_path, copy):
    """`clean` removes whatever carries the mark: a user's directory must never get it."""
    source, inputs = tmp_path / "src", tmp_path / "in"
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "notes.txt").write_text("the user's")
    with pytest.raises(ValueError, match="not empty"):
        runner.make_copy(source, inputs, mine, "orig")
    assert (mine / "notes.txt").exists() and not (mine / runner.MARK).exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert runner.make_copy(source, inputs, empty, "orig").is_dir()
    assert runner.make_copy(source, inputs, copy.parent, "inst").is_dir()  # already the engine's


def test_a_large_log_is_searched_in_pieces_and_saved_buffers_are_not(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_CHUNK", 16)
    log, records = tmp_path / "run.log", tmp_path / "records.bin"
    log.write_bytes(b"x" * 10 + b"log-secret-1234" + b"y" * 80)  # across a piece's edge
    records.write_bytes(b"bin-secret-5678")
    environ = {"LOG_TOKEN": "log-secret-1234", "BIN_TOKEN": "bin-secret-5678"}
    assert runner.leaked([log, records], environ) == ("LOG_TOKEN",)


H20_SECRET_NAMES = (  # names only: found on H20 in nsys's report (review-18, c05)
    "ACCESS_KEY",
    "ALIYUN_API_KEY",
    "DASHSCOPE_API_KEY",
    "ENCODED_ODPS_ACCESS_KEY",
    "META_PASSWORD",
    "NEBULA_ENCODE_ACCESS_PRIVATE_KEY",
    "OPENLM_TOKEN",
    "QWEN_API_KEY",
)


@pytest.mark.parametrize("name", H20_SECRET_NAMES)
def test_the_secret_names_seen_on_h20_are_known_and_kept_out(tmp_path, name):
    """Every name nsys's report held values for on H20: searched for by value, and kept
    out of the program's environment."""
    assert runner.SECRET_NAME.search(name)
    assert not runner._allowed(name)
    report = tmp_path / "collect.nsys-rep"
    report.write_bytes(b"\x00junk" + b"fake-value-for-the-test" + b"\x00")
    assert runner.leaked([report], {name: "fake-value-for-the-test"}) == (name,)


def test_xauthority_is_a_path_not_a_secret(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("display auth in /home/me/.Xauthority\n")
    environ = {"XAUTHORITY": "/home/me/.Xauthority", "GH_AUTH": "/home/me/.Xauthority"}
    assert runner.leaked([log], environ) == ("GH_AUTH",)


def test_the_programs_group_is_taken_once_so_a_reused_process_number_is_never_killed(copy):
    """Review-14 recheck: once the program has ended, the number in `started`
    may belong to another process. The group is noted once, while the program
    runs; a later number there (here: written on purpose) is never acted on."""
    decoy = subprocess.Popen(["sleep", "30"], start_new_session=True)
    out = copy.parent / "g1"
    try:
        script = f"sleep 0.6; echo {decoy.pid} > {out / 'started'}; sleep 0.6"
        outcome = runner.run(
            copy, spec(run=("/bin/sh", "-c", script)), RunPlan(calls=1), [], {}, out
        )
        assert outcome.exit_code == 0 and decoy.poll() is None
    finally:
        decoy.kill()
        decoy.wait()


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_private_directory_is_owner_only_whatever_the_umask(tmp_path):
    old = os.umask(0o277)  # would leave mkdir's 0700 as 0500
    try:
        made = runner.private_dir(tmp_path / "a")
    finally:
        os.umask(old)
    there = tmp_path / "there"
    there.mkdir()
    there.chmod(0o755)
    assert _mode(made) == 0o700 and _mode(runner.private_dir(there)) == 0o700


def test_the_working_directory_homes_and_runs_are_owner_only(tmp_path):
    """On a shared machine other users must not read a run's logs, results or the
    collector's report: the working directory, the copy's HOME and TMPDIR, and the
    run's out_dir are 0700, also when they were there already."""
    source, inputs, work = (tmp_path / n for n in ("src", "in", "work"))
    out_dir = work / "r1"
    for d in (source, inputs, work):
        d.mkdir()
        d.chmod(0o755)
    (inputs / "run_once.py").write_text(PROGRAM)
    old = os.umask(0o022)
    try:
        copy = runner.make_copy(source, inputs, work, "orig")
        (work / "home-orig" / "tmp").mkdir(parents=True)  # a HOME from an earlier run
        out_dir.mkdir()
        for d in (work / "home-orig", work / "home-orig" / "tmp", out_dir):
            d.chmod(0o755)
        outcome = runner.run(copy, spec(), RunPlan(calls=1), [], {}, out_dir)
    finally:
        os.umask(old)
    assert outcome.exit_code == 0
    home = work / "home-orig"
    assert {d.name: _mode(d) for d in (work, home, home / "tmp", out_dir)} == {
        "work": 0o700,
        "home-orig": 0o700,
        "tmp": 0o700,
        "r1": 0o700,
    }


def test_a_runs_directory_outside_the_working_directory_is_refused(copy, tmp_path):
    """Review 18: a run's files, the collector's report among them, never land in
    the artifact directory or anywhere but the owner-only working directory."""
    with pytest.raises(ValueError, match="not inside the working directory"):
        runner.run(copy, spec(), RunPlan(calls=1), [], {}, tmp_path / "artifacts" / "r1")
    assert not (tmp_path / "artifacts").exists()


def test_mask_replaces_values_by_names_and_deletes_a_binary_that_holds_one(tmp_path):
    """Review 21: what a call keeps holds no secret value. Binary is told by content
    (a NUL byte), not by the name: a .txt that is binary is deleted, not edited."""
    log, picture, odd, saved = (
        tmp_path / n for n in ("run.log", "overview.png", "data.txt", "x.4.bin")
    )
    value = "v4lue-of-a-t0ken-123"
    log.write_text(f"token {value} and again {value}\n")
    picture.write_bytes(b"\x89PNG\0" + value.encode())
    odd.write_bytes(b"\0\1" + value.encode())
    saved.write_bytes(value.encode())  # saved outputs are not read
    secrets = {"A_TOKEN": value, "PATH": "/usr/bin:/bin"}
    changed = runner.mask([log, picture, odd, saved], secrets)
    assert changed == {log: ("A_TOKEN",), picture: ("A_TOKEN",), odd: ("A_TOKEN",)}
    assert log.read_text() == "token [A_TOKEN removed] and again [A_TOKEN removed]\n"
    assert not picture.exists() and not odd.exists() and saved.exists()


def test_mask_finds_a_value_as_json_escapes_it_and_masks_returned_text(tmp_path):
    """Review 21 recheck: a value with a quote, a backslash or a non-ASCII letter is
    written differently in summary.json; error messages are masked as well."""
    value = 'p\\a"ss-wörd-123'
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"line": f"x {value} y"}))
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"line": value}, ensure_ascii=False))
    assert runner.mask([summary, plain], {"DB_PASSWORD": value}) == {
        summary: ("DB_PASSWORD",),
        plain: ("DB_PASSWORD",),
    }
    assert json.loads(summary.read_text()) == {"line": "x [DB_PASSWORD removed] y"}
    assert runner.mask_text(f"failed: {value}", {"DB_PASSWORD": value}) == (
        "failed: [DB_PASSWORD removed]"
    )


def test_a_group_left_with_another_users_processes_is_not_waited_on(monkeypatch):
    """Review 23: with the collector raised, its root process can outlive the program in
    the program's group; signalling it answers PermissionError: not ours, not alive."""

    def denied(group, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(runner.os, "killpg", denied)
    runner._signal({12345}, runner.signal.SIGTERM)  # no error
    assert runner._alive(12345) is False
