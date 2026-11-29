"""Access: the `weaveprof` command (UI 3.6).

Responsible for: parsing arguments, calling the one function each command
stands for, printing its result, and returning the exit status.
Not responsible for: any logic of its own. An agent on the GPU machine uses
the MCP server instead; this command is for agent hosts (`mcp`, `install`),
for running on a GPU machine the agent reaches some other way, and for
development.

`profile` prints its result as the last line of standard output and exits
with the result's code. The other commands only call their function for
now; what each prints is added by the change that implements the function.

Exit statuses 0 to 3 mean what they mean in a result (UI 3.2) and nothing
else may produce them by accident: a command line that does not parse exits
with 64, and any exception that escapes a command is the engine's own
failure, status 3.
"""

import argparse
import sys
import traceback
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import NoReturn

from weaveprof import doctor, install, mcp_server, pipeline, seal
from weaveprof.export import TraceSelection
from weaveprof.formats.vocab import ExitCode, HardwareMode


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `weaveprof` command; returns the exit status."""
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except Exception as error:
        traceback.print_exc()
        print(f"weaveprof: internal error: {type(error).__name__}: {error}", file=sys.stderr)
        return ExitCode.INTERNAL


# Exit status for a command line that does not parse. Outside 0..3 on purpose:
# argparse's own default, 2, would read as "stop and ask the user".
USAGE_ERROR = 64


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(USAGE_ERROR, f"{self.prog}: error: {message}\n")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="weaveprof", description="In-kernel timelines for GPU kernels.")
    parser.add_argument("--version", action="version", version=version("weaveprof"))
    commands = parser.add_subparsers(metavar="command", required=True)

    cmd = commands.add_parser("profile", help="profile one kernel; the last output line is JSON")
    cmd.add_argument("source_dir", type=Path, help="the kernel's source; read and copied only")
    cmd.add_argument("input_dir", type=Path, help="run.json, probe.json and what they need")
    cmd.add_argument("--hardware", required=True, choices=[m.value for m in HardwareMode])
    cmd.add_argument("--out", type=Path, help="artifact directory")
    cmd.set_defaults(run=_profile)

    cmd = commands.add_parser("doctor", help="report facts about this machine")
    cmd.set_defaults(run=_doctor)

    cmd = commands.add_parser("verify", help="check the seal of an artifact directory")
    cmd.add_argument("out_dir", type=Path)
    cmd.set_defaults(run=_verify)

    cmd = commands.add_parser("trace", help="export a Perfetto trace again from kept records")
    cmd.add_argument("out_dir", type=Path)
    which = cmd.add_mutually_exclusive_group(required=True)
    which.add_argument("--sm", type=_int_list, help="SMs to export in detail, e.g. 3,17")
    which.add_argument("--cta", type=_int_list, help="CTAs to export in detail")
    cmd.add_argument("--gpu", type=int, default=0)
    cmd.add_argument("--out", type=Path, help="trace file to write")
    cmd.set_defaults(run=_trace)

    cmd = commands.add_parser("clean", help="empty the default run directory")
    cmd.set_defaults(run=_clean)

    cmd = commands.add_parser("mcp", help="serve MCP; started by the agent host")
    cmd.set_defaults(run=_mcp)

    cmd = commands.add_parser("install", help="register skill, MCP server and hooks")
    cmd.add_argument("--agent", required=True, choices=[a.value for a in install.Agent])
    cmd.add_argument("--system", action="store_true", help="system level; needs an administrator")
    cmd.set_defaults(run=_install)
    return parser


def _int_list(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(","))


def _profile(args: argparse.Namespace) -> int:
    result = pipeline.profile(
        args.source_dir, args.input_dir, HardwareMode(args.hardware), args.out
    )
    print(result.line())
    return result.code


def _doctor(args: argparse.Namespace) -> int:
    doctor.doctor()
    return ExitCode.PASS


def _verify(args: argparse.Namespace) -> int:
    seal.verify(args.out_dir)
    return ExitCode.PASS


def _trace(args: argparse.Namespace) -> int:
    selection = TraceSelection(sms=args.sm, ctas=args.cta)
    pipeline.export_trace(args.out_dir, args.gpu, selection, args.out)
    return ExitCode.PASS


def _clean(args: argparse.Namespace) -> int:
    pipeline.clean()
    return ExitCode.PASS


def _mcp(args: argparse.Namespace) -> int:
    mcp_server.serve()
    return ExitCode.PASS


def _install(args: argparse.Namespace) -> int:
    install.install(install.Agent(args.agent), args.system)
    return ExitCode.PASS
