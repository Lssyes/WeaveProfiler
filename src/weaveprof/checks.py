"""Capability: decide whether the measurement can be trusted (Spec 4.4).

Responsible for: the five blocking checks (output, records, overhead,
structure, occupancy) and the register-spill flags, which mark but do not
block. A failed check is reported as problems that say what was measured
and whose move it is.
Not responsible for: producing the evidence (pipeline gathers it), running
anything again, or changing any input.

No check assumes a kind of kernel: none requires particular regions or a
particular number of CTAs (Spec 13).

Not implemented yet.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Evidence:
    """Everything the checks look at, gathered from the runs of one profile call."""


@dataclass(frozen=True)
class CheckResult:
    """What one check found."""


def output(evidence: Evidence) -> CheckResult:
    """Instrumented outputs equal the original's, bit for bit or within the declared tolerance.

    Tells "the call is stateful" apart from "the kernel is not deterministic"
    (UI 1.6).
    """
    raise NotImplementedError("checks.output is not implemented yet")


def records(evidence: Evidence) -> CheckResult:
    """Every begin has an end, no segment is full, every started warp has both anchors,
    and everything declared in probe.json executed at least once."""
    raise NotImplementedError("checks.records is not implemented yet")


def overhead(evidence: Evidence) -> CheckResult:
    """The kernel's steady-state duration changed by less than the limit, in either direction."""
    raise NotImplementedError("checks.overhead is not implemented yet")


def structure(evidence: Evidence) -> CheckResult:
    """The main instructions are equal in number before and after."""
    raise NotImplementedError("checks.structure is not implemented yet")


def occupancy(evidence: Evidence) -> CheckResult:
    """Each SM still fits as many CTAs as before."""
    raise NotImplementedError("checks.occupancy is not implemented yet")


# The blocking checks the pipeline runs, in order. A check is listed here by
# the change that implements it, and no call may pass before all five are.
CHECKS: tuple[Callable[[Evidence], CheckResult], ...] = ()


def stack_flags(evidence: Evidence) -> tuple[dict[str, Any], ...]:
    """Stack reads and writes the instrumented build added inside hot loops.

    Reported on two levels: on a probe itself (attributed to its region), or
    elsewhere (count, whether in a loop, between which two probes).
    """
    raise NotImplementedError("checks.stack_flags is not implemented yet")
