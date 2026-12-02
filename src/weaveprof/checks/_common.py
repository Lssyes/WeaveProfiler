"""What the checks share: the evidence they read, what one returns, how one is
listed, and the declarations of probe.json as the checks name them."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weaveprof.formats.feedback import Problem
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.run import Tolerance
from weaveprof.formats.vocab import Action, Check, Who
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import Instance, Timeline
from weaveprof.platforms.base import Platform

_SHOWN = 5  # how many warps or probes a problem lists by name


@dataclass(frozen=True)
class Process:
    """What one tested process left in one run: its directory and its result.json."""

    directory: Path
    result: dict[str, Any]
    # Durations (ns) of the profiled kernel's launches in this process's timed calls,
    # from the collector's trace (`capture.profiled_launches`); None without one.
    kernel_ns: Any = None


# One run: GPU label -> the process that used that GPU. The pipeline labels
# GPUs so that the same label means the same GPU in every run of one call.
Run = Mapping[str, Process]


@dataclass(frozen=True)
class Evidence:
    """Everything the checks look at, gathered from the runs of one profile call."""

    probe: ProbeSpec
    plan: InjectionPlan
    tolerance: Tolerance | None  # run.json's; None compares outputs bit for bit
    warmup: int  # calls at the start of each timed run that are not counted
    original: tuple[Run, Run]  # runs 1 and 5 (UI 1.5)
    instrumented: tuple[Run, Run]  # runs 3 and 4
    records: Mapping[str, Timeline]  # GPU label -> its decoded records (run 6)
    platform: Platform
    # The profiled kernel as each build compiled it: original, instrumented
    # (`compiled_kernel` finds them).
    kernel: tuple[Instance, Instance]


@dataclass(frozen=True)
class CheckResult:
    """What one check found."""

    check: Check
    passed: bool
    summary: dict[str, Any]  # what goes under its name in summary.json's `checks`
    problems: tuple[Problem, ...]
    next: str | None  # feedback.json's `next` when it failed


_Found = tuple[dict[str, Any], list[Problem], str]
_registered: list[Callable[[Evidence], CheckResult]] = []


def _blocking(find: Callable[[Evidence], _Found]) -> Callable[[Evidence], CheckResult]:
    name = Check(find.__name__)  # a check is named by its word in the vocabulary

    def check(evidence: Evidence) -> CheckResult:
        summary, problems, then = find(evidence)
        passed = not problems
        return CheckResult(
            name, passed, {"pass": passed, **summary}, tuple(problems), None if passed else then
        )

    check.__name__, check.__doc__ = find.__name__, find.__doc__
    _registered.append(check)
    return check


def _problem(check: Check, what: str, action: Action, who: Who, **fields: Any) -> Problem:
    return Problem(check=check, what=what, action=action, who=who, **fields)


def _absent(evidence: Evidence, check: Check) -> list[Problem]:
    """A GPU of the call that has no process in one of the runs (numbered as in UI
    1.5): that run ended early, or the GPUs were matched wrongly. Said, not raised."""
    runs = {
        1: evidence.original[0],
        3: evidence.instrumented[0],
        4: evidence.instrumented[1],
        5: evidence.original[1],
    }
    return [
        _problem(
            check,
            f"run {number} has no process for GPU {gpu}",
            Action.NONE,
            "user",
            measured={"gpu": gpu, "run": number},
        )
        for gpu in sorted(set().union(*runs.values()))
        for number, run in runs.items()
        if gpu not in run
    ]


def _declared(probe: ProbeSpec) -> list[tuple[str, str]]:
    """Every place probe.json declares, as (pointer, how a sentence names it)."""
    found = [(f"/regions/{i}", f"region {r.name!r}") for i, r in enumerate(probe.regions)]
    for i, op in enumerate(probe.async_ops):
        found.append((f"/async/{i}/issue", f"the issue of {op.name!r}"))
        found += [(f"/async/{i}/wait/{j}", f"wait {j} of {op.name!r}") for j in range(len(op.wait))]
    return found


def _executions(timeline: Timeline, ref: str) -> int:
    if ref.endswith("/issue"):
        return len(timeline.issues.get(ref.removesuffix("/issue"), ()))
    return len(timeline.spans.get(ref, ()))


def _loops(plan: InjectionPlan, ref: str) -> list[list[int]]:
    """The line ranges of the loops around a declaration's first probe, innermost first."""
    site = next((s for s in plan.sites if any(m.ref == ref for m in s.marks)), None)
    return [list(loop) for loop in site.loops] if site else []


def _busiest(evidence: Evidence, gpus: Mapping[str, Timeline]) -> list[dict[str, Any]]:
    """The declarations that wrote the most records, with the loops around them.

    A region or wait writes two records per execution, an issue one. This is
    what fills the buffer; it is not what costs time (see `overhead`).
    """
    counts = []
    for ref, _ in _declared(evidence.probe):
        executions = sum(_executions(t, ref) for t in gpus.values())
        counts.append((executions * (1 if ref.endswith("/issue") else 2), ref))
    return [
        {"declaration": f"probe.json:{ref}", "records": n, "loops": _loops(evidence.plan, ref)}
        for n, ref in sorted(counts, key=lambda c: -c[0])[:_SHOWN]  # ties: as declared
        if n
    ]
