"""Plain data passed between capability modules.

Responsible for: naming the in-memory records that one capability produces
and another consumes. They carry no behaviour, so that capability modules
never need to import each other (Spec 9).
Not responsible for: anything stored in a file (formats), or the injection
plan (frontends, because a frontend produces it).

Each record gets its fields from the change that first produces one.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RunPlan:
    """What one run of the program under test does inside the helper library (UI 1.5)."""


@dataclass(frozen=True)
class RunOutcome:
    """What one run of the program under test left behind."""


@dataclass(frozen=True)
class CaptureData:
    """Kernel windows and hardware counters collected around one run."""


@dataclass(frozen=True)
class Timeline:
    """Decoded records of the profiled launch on one GPU."""
