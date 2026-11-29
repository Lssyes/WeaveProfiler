"""run.json: how to build the kernel and run it once (UI 1.4).

Responsible for: the shape and defaults of run.json.
Not responsible for: executing anything (runner). There is deliberately no
field for choosing GPUs: which GPU to use, queueing and locking are the
caller's business and go into `env` or `wrap` (Spec 5.3).
"""

from pathlib import Path

from pydantic import Field

from weaveprof.formats._base import Strict
from weaveprof.formats.feedback import read_input

FILE_NAME = "run.json"


class Tolerance(Strict):
    """Allowed difference between outputs; the numbers are decided by a human (UI 1.6)."""

    rtol: float = Field(ge=0)
    atol: float = Field(ge=0)


class RunSpec(Strict):
    """The whole of run.json."""

    # Each item is one shell command line, run in order at the root of the
    # copy. They must be repeatable: the engine builds the instrumented copy
    # more than once (UI 1.5).
    build: tuple[str, ...] = ()
    # The program under test, as an argument list (one item per argument, no
    # shell). Starting several processes is its own business.
    run: tuple[str, ...] = Field(default=("python", "run_once.py"), min_length=1)
    # An argument list placed unchanged in front of every run, outside the
    # collector as well. A GPU lock or a job-submission command goes here.
    wrap: tuple[str, ...] = ()
    # Environment variables to set on top of the allow-list.
    env: dict[str, str] = {}
    # Absent means outputs are compared bit for bit.
    tolerance: Tolerance | None = None
    # Longest one run may take, counted from when the tested process starts.
    timeout_s: int = Field(default=600, gt=0)
    # Only needed when the engine finds several candidate binaries.
    binary: str | None = None


def load(input_dir: Path) -> RunSpec:
    """Read and validate `<input_dir>/run.json`; raise Rejected on any violation."""
    return read_input(RunSpec, input_dir / FILE_NAME)
