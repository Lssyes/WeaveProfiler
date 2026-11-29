"""The CUDA C++ frontend.

Responsible for: reading CUDA C++ source with a syntax tree, checking each
location of probe.json against the rules of UI 2.4, and writing the
instrumented copy using the macros of the CUDA C++ recorder.
Not responsible for: the recorder itself (recorders), building or running.

Not implemented yet: `plan` arrives in rw/02-inject-local (one function) and
rw/03-inject-scope (across functions and files), `write` in
rw/05-inject-write, `find_binaries` in rw/11-checks-binary.
"""

from pathlib import Path

from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, RecorderConstants


class CudaCpp:
    name = "cuda_cpp"
    suffixes = (".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp")

    def plan(self, probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
        raise NotImplementedError("cuda_cpp.plan arrives in rw/02-inject-local")

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        raise NotImplementedError("cuda_cpp.write arrives in rw/05-inject-write")

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Nothing: the recorder is compiled into the copy."""
        return {}

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        raise NotImplementedError("cuda_cpp.find_binaries arrives in rw/11-checks-binary")
