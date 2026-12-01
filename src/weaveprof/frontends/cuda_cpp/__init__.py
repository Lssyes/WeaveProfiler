"""The CUDA C++ frontend.

Responsible for: reading CUDA C++ source with a syntax tree, checking each
location of probe.json against the rules of UI 2.4, and writing the
instrumented copy using the macros of the CUDA C++ recorder.
Not responsible for: the recorder itself (recorders), building or running.

    tree   the syntax tree of one file, and how lines map onto it
    local  where probes go, as far as one function can tell
    scope  what probes need between functions: scope objects and call sites

Not implemented yet: `write` and `find_binaries`.
"""

from pathlib import Path

from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, RecorderConstants
from weaveprof.frontends.cuda_cpp import local, scope
from weaveprof.frontends.cuda_cpp.tree import parse_files


class CudaCpp:
    name = "cuda_cpp"
    # Any C or C++ source or header: kernels pull in headers of every spelling.
    suffixes = (".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx")
    suffixes += (".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".tpp")

    def plan(self, probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
        sources = parse_files(probe.sources, source_dir)
        sites = local.place(probe, sources)
        return InjectionPlan(self.name, sites, scope.scopes(probe, sources, sites))

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        raise NotImplementedError("cuda_cpp.write is not implemented yet")

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Nothing: the recorder is compiled into the copy."""
        return {}

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        raise NotImplementedError("cuda_cpp.find_binaries is not implemented yet")
