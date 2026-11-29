"""The command line: every command of UI 3.6 parses; none pretends to work yet."""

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
    assert "not implemented yet" in captured.err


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
def test_bad_arguments_are_usage_errors(argv):
    with pytest.raises(SystemExit) as exit_:
        cli.main(argv)
    assert exit_.value.code == 2
