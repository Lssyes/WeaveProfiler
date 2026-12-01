"""The CUDA C++ frontend.

Responsible for: reading CUDA C++ source with a syntax tree, checking each
location of probe.json against the rules of UI 2.4, and writing the
instrumented copy using the macros of the CUDA C++ recorder.
Not responsible for: the recorder itself (recorders), building or running.

    tree        the syntax tree of one file, and how lines map onto it
    local       where probes go, as far as one function can tell
    scope       what probes need between functions: scope objects and call sites
    instrument  the text of the instrumented files

Not implemented yet: `find_binaries`.
"""

from dataclasses import asdict
from pathlib import Path

from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, RecorderConstants
from weaveprof.frontends.cuda_cpp import instrument, local, scope
from weaveprof.frontends.cuda_cpp.tree import parse_files
from weaveprof.recorders import cuda_cpp as recorder


class CudaCpp:
    name = "cuda_cpp"
    # Any C or C++ source or header: kernels pull in headers of every spelling.
    suffixes = (".cu", ".cuh", ".c", ".cc", ".cpp", ".cxx")
    suffixes += (".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".tpp")

    def plan(self, probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
        sources = parse_files(probe.sources, source_dir)
        sites = local.place(probe, sources)
        scopes = scope.scopes(probe, sources, sites)
        touched = sorted({site.file for site in sites} | {site.file for site in scopes})
        originals = {name: sources[name].raw for name in touched}
        return InjectionPlan(self.name, sites, scopes, originals)

    def write(self, plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
        """Each file the plan touches, with the recorder for these constants at its top."""
        text = recorder.text(**asdict(constants))
        for name, data in instrument.files(plan, text).items():
            path = copy_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def pasted_header(self) -> str:
        """The recorder, after its constants."""
        return recorder.header()

    def run_env(self, constants: RecorderConstants) -> dict[str, str]:
        """Nothing: the recorder is compiled into the copy."""
        return {}

    def find_binaries(self, copy_dir: Path, home_dir: Path, kernel: str) -> list[Path]:
        raise NotImplementedError("cuda_cpp.find_binaries is not implemented yet")
