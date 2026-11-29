"""The CUDA C++ frontend.

Responsible for: reading CUDA C++ source with a syntax tree, checking each
location of probe.json against the rules of UI 2.4, and writing the
instrumented copy using the macros of the CUDA C++ recorder.
Not responsible for: the recorder itself (recorders), building or running.

    tree   the syntax tree of one file, and how lines map onto it
    local  where probes go, as far as one function can tell

Not implemented yet: `plan` needs the scope objects and call sites of
rw/03-inject-scope on top of `local.place`; `write` arrives in
rw/05-inject-write, `find_binaries` in rw/11-checks-binary.
"""

from pathlib import Path

from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, RecorderConstants


class CudaCpp:
    name = "cuda_cpp"
    suffixes = (".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp")

    def plan(self, probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
        raise NotImplementedError("cuda_cpp.plan arrives in rw/03-inject-scope")

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        raise NotImplementedError("cuda_cpp.write arrives in rw/05-inject-write")

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Nothing: the recorder is compiled into the copy."""
        return {}

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        raise NotImplementedError("cuda_cpp.find_binaries arrives in rw/11-checks-binary")
