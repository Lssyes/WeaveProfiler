"""Capability: decide whether the measurement can be trusted (Spec 4.4).

Responsible for: the five blocking checks (output, records, overhead,
structure, occupancy) and the register-spill flags, which mark but do not
block. A failed check is reported as problems that say what was measured
and whose move it is.
Not responsible for: producing the evidence (pipeline gathers it), running
anything again, or changing any input.

No check assumes a kind of kernel: none requires particular phases or a
particular number of CTAs (Spec 13).

Not implemented yet: output, records and overhead arrive in rw/10-checks,
structure and occupancy in rw/11-checks-binary, the flags after the first
end-to-end run.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weaveprof.formats.feedback import Problem
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.run import RunSpec
from weaveprof.formats.vocab import Check
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import CaptureData, RunOutcome, Timeline
from weaveprof.platforms.base import Platform


@dataclass(frozen=True)
class Evidence:
    """Everything the checks look at, gathered from the runs of one profile call."""

    probe: ProbeSpec
    run: RunSpec
    plan: InjectionPlan
    platform: Platform
    orig_runs: tuple[RunOutcome, ...]  # the timed runs of the original
    inst_runs: tuple[RunOutcome, ...]  # the timed runs of the final instrumented build
    captures: tuple[CaptureData, ...]  # kernel windows of the timed runs, when collected
    timelines: tuple[Timeline, ...]  # one per GPU
    orig_binaries: tuple[Path, ...]
    inst_binaries: tuple[Path, ...]


@dataclass(frozen=True)
class CheckResult:
    check: Check
    passed: bool
    measured: dict[str, Any]  # becomes this check's block in summary.json
    problems: tuple[Problem, ...]


def output(evidence: Evidence) -> CheckResult:
    """Instrumented outputs equal the original's, bit for bit or within the declared tolerance.

    Tells "the call is stateful" apart from "the kernel is not deterministic"
    (UI 1.6).
    """
    raise NotImplementedError("checks.output arrives in rw/10-checks")


def records(evidence: Evidence) -> CheckResult:
    """Every begin has an end, no slot is full, every started warp has both anchors,
    and everything declared in probe.json executed at least once."""
    raise NotImplementedError("checks.records arrives in rw/10-checks")


def overhead(evidence: Evidence) -> CheckResult:
    """The kernel's steady-state duration changed by less than the limit, in either direction."""
    raise NotImplementedError("checks.overhead arrives in rw/10-checks")


def structure(evidence: Evidence) -> CheckResult:
    """The main instructions are equal in number before and after."""
    raise NotImplementedError("checks.structure arrives in rw/11-checks-binary")


def occupancy(evidence: Evidence) -> CheckResult:
    """Each SM still fits as many CTAs as before."""
    raise NotImplementedError("checks.occupancy arrives in rw/11-checks-binary")


# The blocking checks the pipeline runs, in order. A check is listed here by
# the change that implements it, and no call may pass before all five are.
CHECKS: tuple[Callable[[Evidence], CheckResult], ...] = ()


def stack_flags(evidence: Evidence) -> tuple[dict[str, Any], ...]:
    """Stack reads and writes the instrumented build added inside hot loops.

    Reported on two levels: on a probe itself (attributed to its phase), or
    elsewhere (count, whether in a loop, between which two probes).
    """
    raise NotImplementedError("checks.stack_flags arrives after the first end-to-end run")
