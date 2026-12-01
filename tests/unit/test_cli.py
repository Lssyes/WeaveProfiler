"""The command line: every command of UI 3.6 parses; none pretends to work yet.

Statuses 0 to 3 are the result codes of UI 3.2, so nothing else may exit
with 1 or 2: a bad command line exits with 64, a crash with 3.
"""

import subprocess
import sys

import pytest

from weaveprof import cli
from weaveprof.formats.vocab import ExitCode

COMMANDS = [
    ["profile", "src", "input", "--hardware", "off"],
    ["profile", "src", "input", "--hardware", "sudo", "--out", "out"],
    ["doctor"],
    ["verify", "out"],
    ["trace", "out", "--sm", "3,17"],
    ["trace", "out", "--cta", "4", "--gpu", "1", "--out", "t.gz"],
    ["clean"],
    ["mcp"],
    ["install", "--agent", "claude-code"],
    ["install", "--agent", "qwen", "--system"],
]


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--help"])
    assert exit_.value.code == 0
    text = capsys.readouterr().out
    for name in ("profile", "doctor", "verify", "trace", "clean", "mcp", "install"):
        assert name in text


@pytest.mark.parametrize("argv", COMMANDS, ids=lambda argv: " ".join(argv))
def test_command_says_it_is_not_implemented(argv, capsys):
    assert cli.main(argv) == ExitCode.INTERNAL
    captured = capsys.readouterr()
    assert captured.out == ""
    last = captured.err.strip().splitlines()[-1]
    assert last.startswith("weaveprof: internal error: NotImplementedError: ")
    assert last.endswith(" is not implemented yet")


def test_any_crash_is_status_3_with_the_message_last(monkeypatch, capsys):
    def crash():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cli.doctor, "doctor", crash)
    assert cli.main(["doctor"]) == ExitCode.INTERNAL
    last = capsys.readouterr().err.strip().splitlines()[-1]
    assert last == "weaveprof: internal error: RuntimeError: disk on fire"


@pytest.mark.parametrize(
    "argv",
    [
        ["profile", "src", "input"],
        ["profile", "src", "input", "--hardware", "auto"],
        ["trace", "out"],
        ["trace", "out", "--sm", "1", "--cta", "2"],
        ["install", "--agent", "other"],
        [],
    ],
    ids=["no-hardware", "bad-hardware", "trace-nothing", "trace-both", "bad-agent", "empty"],
)
def test_bad_arguments_exit_outside_the_result_codes(argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)
    assert exit_.value.code == cli.USAGE_ERROR == 64
    assert exit_.value.code not in set(ExitCode)
    assert "usage: weaveprof" in capsys.readouterr().err


def test_the_real_process_exits_with_these_statuses():
    def status(*argv):
        code = "import sys; from weaveprof.cli import main; sys.exit(main())"
        return subprocess.run([sys.executable, "-c", code, *argv], capture_output=True).returncode

    assert status("--help") == 0
    assert status("doctor") == 3
    assert status("profile", "src") == 64
