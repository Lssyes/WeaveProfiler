"""What a frontend is: one way of writing kernels (Spec 9).

Responsible for: the interface every frontend implements, and naming the
data it exchanges with the rest of the engine.
Not responsible for: any particular language (one module per frontend), or
what a record looks like (recorders).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from weaveprof.formats.probe import ProbeSpec


@dataclass(frozen=True)
class InjectionPlan:
    """Everything needed to write the instrumented copy. Same input, same plan."""


@dataclass(frozen=True)
class RecorderConstants:
    """Compile-time constants written into the instrumented copy (UI 1.5).

    Switching from the counting build to the final build is writing the copy
    again with different constants and rebuilding.
    """


class Frontend(Protocol):
    name: str
    suffixes: tuple[str, ...]  # source file suffixes this frontend reads

    def plan(self, probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
        """Decide where every probe goes. Reads the source, changes nothing.

        Raises Rejected when a location in probe.json is not legal, with the
        nearest legal one in each problem.
        """

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        """Write the instrumented files into the copy (Spec 4.1 item 1)."""

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Environment the instrumented run needs.

        Extension hook (Spec 9): a frontend whose probes are inserted while
        the program runs passes what it needs through here.
        """

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        """Files produced by the build or the run that contain the kernel."""
