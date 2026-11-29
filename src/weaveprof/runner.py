"""Capability: build a copy and run the program under test (Spec 4.1 item 3).

Responsible for: copying the source and the input files into a working copy;
running the `build` commands; starting one run with an allow-listed
environment, the caller's `wrap` outermost, and a timeout; collecting what
each tested process reported.
Not responsible for: choosing GPUs, queueing or locking. Those belong to the
caller and arrive through `wrap` and `env` (Spec 5.3). What a run measures
is decided by the plan it is given (pipeline).

Not implemented yet: arrives in rw/07-runner.
"""

from pathlib import Path

from weaveprof.formats.run import RunSpec
from weaveprof.model import RunOutcome, RunPlan


def make_copy(source_dir: Path, input_dir: Path, work_dir: Path, name: str) -> Path:
    """Copy the source directory, then the input files into the copy's root.

    Raises Rejected when an input file has the same name as a source file,
    or when `input_dir` is inside `source_dir` (UI 3.1).
    """
    raise NotImplementedError("runner.make_copy arrives in rw/07-runner")


def build(copy_dir: Path, spec: RunSpec, log: Path) -> int:
    """Run the `build` commands in order; return the first non-zero exit status, else 0."""
    raise NotImplementedError("runner.build arrives in rw/07-runner")


def run(
    copy_dir: Path,
    spec: RunSpec,
    plan: RunPlan,
    command_prefix: list[str],
    extra_env: dict[str, str],
    out_dir: Path,
) -> RunOutcome:
    """Run the tested program once.

    The command is `spec.wrap + command_prefix + spec.run`: `wrap` stays
    outermost so that whatever it selects is already decided when the
    collector in `command_prefix` starts (UI 1.4). The timeout counts from
    the moment the tested process starts, not from when `wrap` was started.
    """
    raise NotImplementedError("runner.run arrives in rw/07-runner")
