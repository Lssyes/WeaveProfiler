"""Capability: decide whether the measurement can be trusted (Spec 4.4).

Responsible for: the five blocking checks (output, records, overhead,
structure, occupancy) and the register-spill flags, which mark but do not
block. A failed check is reported as problems that say what was measured
and whose move it is.
Not responsible for: producing the evidence (pipeline gathers it), running
anything again, or changing any input.

No check assumes a kind of kernel: none requires particular regions or a
particular number of CTAs (Spec 13).

One module per check. A check is a function named after its word in
`vocab.Check`, marked `@_blocking`, in a module imported here: that is all
it takes to list it in CHECKS, in the order of the words. It returns what
goes under its name in summary.json's `checks`, its problems, and the
`next` sentence for when it fails; whether it passed is whether it found
problems.

`compiled_kernel` finds the profiled kernel in the two builds before the
checks run: the pipeline needs its name for the collector's trace too.
`launches_per_call` says whether that kernel's launches in the trace fit the
traced calls; its problems go with the overhead check and the input.
"""

from collections.abc import Callable
from typing import Any

from weaveprof.checks._binary import compiled_kernel, occupancy, structure
from weaveprof.checks._common import CheckResult, Evidence, Process, Run, _registered
from weaveprof.checks._launches import launches_per_call
from weaveprof.checks._output import output
from weaveprof.checks._overhead import DRIFT_LIMIT_PCT, LIMIT_PCT, overhead
from weaveprof.checks._records import records
from weaveprof.formats.vocab import Check

__all__ = [
    "CHECKS",
    "LIMIT_PCT",
    "DRIFT_LIMIT_PCT",
    "CheckResult",
    "Evidence",
    "Process",
    "Run",
    "compiled_kernel",
    "launches_per_call",
    "occupancy",
    "output",
    "overhead",
    "records",
    "stack_flags",
    "structure",
]


# The blocking checks the pipeline runs, in order. A check is listed here by
# the change that implements it; all five are. In the order of their words in
# vocab.Check.
CHECKS: tuple[Callable[[Evidence], CheckResult], ...] = tuple(
    sorted(_registered, key=lambda check: list(Check).index(Check(check.__name__)))
)


def stack_flags(evidence: Evidence) -> tuple[dict[str, Any], ...]:
    """Stack reads and writes the instrumented build added inside hot loops.

    Reported on two levels: on a probe itself (attributed to its region), or
    elsewhere (count, whether in a loop, between which two probes).
    """
    raise NotImplementedError("checks.stack_flags is not implemented yet")
