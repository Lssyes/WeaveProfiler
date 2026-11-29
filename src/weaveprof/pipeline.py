"""Orchestration: one profile call from input directory to artifact directory (Spec 3).

Responsible for: the order of steps: load the input, plan the injection,
build the original and the instrumented copy, run each the planned number of
times, decode, check, summarise, draw, export, seal; turning the problems any
step raises into feedback.json and the result line; the artifact directory.
Not responsible for: how any step is done. Every step is one call into a
capability module. This is the only module that calls more than one of them.

The command line and the MCP server both end up here: there is one pipeline
and one set of checks (UI 3.6).

Not implemented yet: `profile` arrives in rw/12-pipeline, the rest after
the first end-to-end run.
"""

from pathlib import Path

from weaveprof.export import TraceSelection
from weaveprof.formats.result import ProfileResult
from weaveprof.formats.summary import TraceCover
from weaveprof.formats.vocab import HardwareMode


def profile(
    source_dir: Path, input_dir: Path, hardware: HardwareMode, out_dir: Path | None
) -> ProfileResult:
    """Profile the kernel named in `<input_dir>/probe.json` (UI 3.1).

    `source_dir` is only read and copied. `input_dir` holds what the agent
    wrote and must be outside `source_dir`. `out_dir` defaults to a new
    directory under the default run directory.

    Never raises: the engine's own failures come back as a result with
    code 3 and the message in `error`, so that both the command line and an
    MCP call have something to show (UI 3.2).
    """
    raise NotImplementedError("pipeline.profile arrives in rw/12-pipeline")


def export_trace(
    out_dir: Path, gpu: int, selection: TraceSelection, path: Path | None
) -> tuple[Path, TraceCover]:
    """Export a Perfetto trace again from the records kept in `out_dir` (UI 4.5)."""
    raise NotImplementedError("pipeline.export_trace arrives after the first end-to-end run")


def clean() -> int:
    """Delete the default run directory's contents; return the bytes freed (UI 3.6).

    The engine never deletes passed artifacts on its own.
    """
    raise NotImplementedError("pipeline.clean arrives after the first end-to-end run")
