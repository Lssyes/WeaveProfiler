"""Frontends: the ways of writing kernels the engine understands (Spec 9).

Responsible for: the list of frontends and choosing one for a set of source
files. Adding a frontend is adding a module and one entry to FRONTENDS.
Not responsible for: what a frontend does (base, and each frontend module).
"""

from collections.abc import Iterable
from pathlib import PurePosixPath

from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import Frontend
from weaveprof.frontends.cuda_cpp import CudaCpp

FRONTENDS: tuple[Frontend, ...] = (CudaCpp(),)


def get(name: str) -> Frontend:
    """The frontend with this name."""
    return {frontend.name: frontend for frontend in FRONTENDS}[name]


def for_sources(files: Iterable[str]) -> Frontend:
    """The one frontend that reads every one of these files; Rejected if there is none."""
    suffixes = {PurePosixPath(name).suffix for name in files}
    matches = [frontend for frontend in FRONTENDS if suffixes <= set(frontend.suffixes)]
    if len(matches) == 1:
        return matches[0]
    problem = Problem(
        check=Check.INPUT,
        what="no single supported kernel language covers these source files",
        measured={
            "suffixes": sorted(suffixes),
            "supported": {frontend.name: list(frontend.suffixes) for frontend in FRONTENDS},
        },
        where="probe.json:/sources",
        action=Action.NONE,
        who="user",
    )
    raise Rejected([problem], next="Ask the user: this kernel language is not supported.")
