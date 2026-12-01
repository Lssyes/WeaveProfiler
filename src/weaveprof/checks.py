"""Capability: decide whether the measurement can be trusted (Spec 4.4).

Responsible for: the five blocking checks (output, records, overhead,
structure, occupancy) and the register-spill flags, which mark but do not
block. A failed check is reported as problems that say what was measured
and whose move it is.
Not responsible for: producing the evidence (pipeline gathers it), running
anything again, or changing any input.

No check assumes a kind of kernel: none requires particular regions or a
particular number of CTAs (Spec 13).

A check is a function named after its word in `vocab.Check`, marked
`@_blocking`: that is all it takes to list it in CHECKS. It returns what
goes under its name in summary.json's `checks`, its problems, and the
`next` sentence for when it fails; whether it passed is whether it found
problems.

Structure and occupancy are not implemented yet (PR 11).
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats.feedback import Problem
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.records import TAG_END
from weaveprof.formats.run import Tolerance
from weaveprof.formats.vocab import Action, Check, Who
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import Timeline

LIMIT_PCT = 10.0  # how far the kernel's time may move either way (Spec 4.4)
_SHOWN = 5  # how many warps or probes a problem lists by name


@dataclass(frozen=True)
class Process:
    """What one tested process left in one run: its directory and its result.json."""

    directory: Path
    result: dict[str, Any]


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


# --- output -----------------------------------------------------------------


@_blocking
def output(evidence: Evidence) -> _Found:
    """Instrumented outputs equal the original's, bit for bit or within the declared tolerance.

    Tells "the call is stateful" apart from "the kernel is not deterministic"
    (UI 1.6): the original runs twice and saves two calls each time. Only when
    both runs agree call for call, and the two calls differ, is it the call.
    """
    tolerance, problems = evidence.tolerance, []
    repeat = rerun = True
    first, second = evidence.original
    for gpu in sorted(first):
        a, b = _saved(first[gpu]), _saved(second[gpu])
        early, late = sorted(a)
        for name in a[early]:
            a1, a2, b1, b2 = (_load(s[c][name]) for s in (a, b) for c in (early, late))
            across = _difference(a1, b1, tolerance) or _difference(a2, b2, tolerance)
            within = _difference(a1, a2, tolerance) or _difference(b1, b2, tolerance)
            rerun, repeat = rerun and not across, repeat and not within
            measured = {"gpu": gpu, "output": name}
            if within and not across:
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"output {name!r} differs between calls {early} and {late} of one run, "
                        "while the two runs of the original agree call for call",
                        Action.MAKE_CALL_REPEATABLE,
                        "agent",
                        where="run_once.py",
                        why="`call` changes something it reads, so each call starts from what the "
                        "one before left (UI 1.2 rule 1)",
                        measured={**measured, "calls": [early, late], **within},
                    )
                )
            elif across or within:
                beyond = " beyond the declared tolerance" if tolerance else ""
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"the original kernel's output {name!r} differs{beyond} between runs "
                        "given the same input",
                        Action.DECLARE_TOLERANCE,
                        "user",
                        where="run.json:/tolerance",
                        measured={**measured, **(across or within)},
                    )
                )
            else:
                for run in evidence.instrumented:
                    saved = _saved(run[gpu])
                    changed = next(
                        (
                            (call, found)
                            for call in sorted(saved)
                            if (found := _difference(a1, _load(saved[call][name]), tolerance))
                        ),
                        None,
                    )
                    if changed:
                        problems.append(
                            _problem(
                                Check.OUTPUT,
                                f"the instrumented build's output {name!r} differs from the "
                                "original's, which agrees with itself",
                                Action.NONE,
                                "user",
                                measured={**measured, "call": changed[0], **changed[1]},
                            )
                        )
                        break
    summary: dict[str, Any] = {
        "mode": "tolerance" if tolerance else "bitwise",
        "orig_repeat_identical": repeat,
        "orig_rerun_identical": rerun,
    }
    if tolerance:
        summary["tolerance"] = tolerance.model_dump()
    if any(p.who == "user" for p in problems):
        then = (
            "Stop and show the user the problems marked who: user. The probes do not change "
            "a kernel's results by design: do not change the kernel, and do not set or loosen "
            "a tolerance yourself."
        )
    else:
        then = "Make `call` in run_once.py restore what it changes, then call again."
    return summary, problems, then


@dataclass(frozen=True)
class _Saved:
    path: Path
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _Array:
    raw: bytes
    dtype: str
    shape: tuple[int, ...]


def _saved(process: Process) -> dict[int, dict[str, _Saved]]:
    """The outputs one process saved: call number -> output name -> where it is."""
    return {
        int(call): {
            name: _Saved(process.directory / entry["file"], entry["dtype"], tuple(entry["shape"]))
            for name, entry in outputs.items()
        }
        for call, outputs in process.result.get("outputs", {}).items()
    }


def _load(saved: _Saved) -> _Array:
    return _Array(saved.path.read_bytes(), saved.dtype, saved.shape)


# Element types as the helper writes them (torch's names, or an array interface's
# typestr) that numpy reads directly.
_TORCH = {
    "torch.float64": "<f8",
    "torch.float32": "<f4",
    "torch.float16": "<f2",
    "torch.int64": "<i8",
    "torch.int32": "<i4",
    "torch.int16": "<i2",
    "torch.int8": "|i1",
    "torch.uint8": "|u1",
    "torch.bool": "|b1",
}


def _values(array: _Array) -> np.ndarray | None:
    """The elements as float64, or None for a type numpy cannot read (fp8, complex)."""
    if array.dtype == "torch.bfloat16":  # the top half of a float32
        return (np.frombuffer(array.raw, "<u2").astype(np.uint32) << 16).view("<f4").astype(float)
    try:
        kind = np.dtype(_TORCH.get(array.dtype, array.dtype))
    except TypeError:
        return None
    return np.frombuffer(array.raw, kind).astype(float) if kind.kind in "fiub" else None


def _difference(a: _Array, b: _Array, tolerance: Tolerance | None) -> dict[str, Any] | None:
    """None when equal: bit for bit, or within the tolerance. Otherwise where and by how much."""
    if (a.dtype, a.shape) != (b.dtype, b.shape) or len(a.raw) != len(b.raw):
        return {"dtype": [a.dtype, b.dtype], "shape": [list(a.shape), list(b.shape)]}
    if a.raw == b.raw:
        return None
    n = math.prod(a.shape)
    same = (
        np.frombuffer(a.raw, np.uint8).reshape(n, -1)
        == np.frombuffer(b.raw, np.uint8).reshape(n, -1)
    ).all(axis=1)
    x, y = _values(a), _values(b)
    if tolerance and x is not None and y is not None:
        with np.errstate(invalid="ignore"):
            near = np.abs(x - y) <= tolerance.atol + tolerance.rtol * np.abs(y)
        same |= near | (np.isnan(x) & np.isnan(y))
    if same.all():
        return None
    differ = ~same
    found: dict[str, Any] = {"elements_differing": int(differ.sum()), "of": n}
    if (
        x is None or y is None
    ):  # a type numpy cannot read: compared bit for bit, any tolerance aside
        at = int(np.argmax(differ))
        return {**found, "first_at": _index(at, a.shape), "compared": "bytes"}
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(differ, np.abs(x - y), 0.0)
        gap = np.nan_to_num(gap, nan=np.inf)
        relative = np.where(differ & (y != 0), gap / np.abs(y), 0.0)
    at = int(np.argmax(gap))
    return {
        **found,
        "max_abs_diff": _number(gap[at]),
        "max_rel_diff": _number(relative.max()),
        "at": _index(at, a.shape),
        "values": [_number(x[at]), _number(y[at])],
    }


def _index(flat: int, shape: tuple[int, ...]) -> list[int]:
    return [int(i) for i in np.unravel_index(flat, shape)] if shape else []


def _number(value: float) -> float | str:
    """A float JSON can hold: inf and nan as text."""
    value = float(value)
    return value if math.isfinite(value) else str(value)


# --- records ----------------------------------------------------------------


@_blocking
def records(evidence: Evidence) -> _Found:
    """Every begin has an end, no segment is full, every started warp has both anchors,
    and everything declared in probe.json executed at least once.

    Also fails on what the recorder flags in a segment's header: a call it saw
    that was not wrapped, a caller writing while a callee held its cursor (UI
    appendix 29, 30); on records out of time order, on ids this build did not
    plant; and, when probe.json names an `entry`, on warps that saw different
    numbers of launches. Counted over all GPUs of the call.
    """
    probe, gpus = evidence.probe, evidence.records
    found: list[Problem] = []
    problem = _records_problem(found)
    warps = {gpu: t.warps for gpu, t in gpus.items()}

    never = []
    for ref, label in _declared(probe):
        if not any(_executions(t, ref) for t in gpus.values()):
            never.append(ref)
            problem(
                f"{label} was declared but never executed: move it to a line that runs in "
                "this call, or remove it",
                Action.MOVE,
                where=f"probe.json:{ref}",
                measured={"executions": 0},
            )
    unpaired = {
        ref: sum(t.unpaired.get(ref, 0) for t in gpus.values()) for ref, _ in _declared(probe)
    }
    for ref, label in _declared(probe):
        if unpaired[ref]:
            problem(
                f"{unpaired[ref]} begin or end records of {label} did not pair up",
                Action.MOVE,
                where=f"probe.json:{ref}",
                measured={
                    "unpaired": unpaired[ref],
                    "executions": sum(_executions(t, ref) for t in gpus.values()),
                },
            )
    without_issue = 0
    for index, op in enumerate(probe.async_ops):
        ref = f"/async/{index}"
        n = sum(t.waits_without_issue.get(ref, 0) for t in gpus.values())
        without_issue += n
        if n:
            problem(
                f"{n} waits on {op.name!r} have no issue to pair with in their CTA",
                Action.MOVE,
                where=f"probe.json:{ref}/issue",
                measured={
                    "issued": sum(_executions(t, f"{ref}/issue") for t in gpus.values()),
                    "waits": sum(
                        _executions(t, f"{ref}/wait/{j}")
                        for t in gpus.values()
                        for j in range(len(op.wait))
                    ),
                    "without_issue": n,
                    "issue_loops": _loops(evidence.plan, f"{ref}/issue"),
                },
            )
    backwards = sum(t.out_of_order for t in gpus.values())
    if backwards:
        first = next(t.first_out_of_order for t in gpus.values() if t.first_out_of_order)
        problem(
            f"{backwards} records are earlier than the record before them in the same "
            "warp: usually a call the tool did not see, so put the region around the call",
            Action.MOVE,
            measured={
                "records": backwards,
                "first_between": [_site_of(evidence.plan, t) for t in first],
            },
        )
    unknown = sum(t.unknown_tags for t in gpus.values())
    if unknown:
        problem(
            f"{unknown} records carry probe ids this build was not planned with: the kernel "
            "that ran is not the one built from this probe.json",
            Action.NONE,
            "user",
            measured={"records": unknown},
        )

    full = {gpu: w[w["lost"] > 0] for gpu, w in warps.items()}
    n_full = sum(len(w) for w in full.values())
    if n_full:
        problem(
            f"{n_full} warps filled their part of the record buffer and lost "
            f"{sum(int(w['lost'].sum()) for w in full.values())} records",
            Action.WIDEN,
            measured={
                "records": _total(warps),
                "full_warps": n_full,
                "most_lost": _listed(full, "lost"),
                "most_records": _busiest(evidence, gpus),
            },
        )
    cut = {gpu: w[~w["closed"] & (w["lost"] == 0)] for gpu, w in warps.items()}
    n_cut = sum(len(w) for w in cut.values())
    if n_cut:
        problem(
            f"{n_cut} warps have no exit anchor: the kernel may end those threads itself "
            "(trap, exit)",
            Action.NONE,
            "user",
            measured={"warps": n_cut, "first": _listed(cut, None)},
        )
    flagged = {
        key: sum(int(w[key].sum()) for w in warps.values()) for key in ("unwrapped", "stale")
    }
    if flagged["unwrapped"]:
        problem(
            f"{flagged['unwrapped']} warps entered a function with probes through a call the "
            "tool did not wrap (a function pointer, a macro, a constructor): put the region "
            "around that call instead of inside the function",
            Action.MOVE,
            measured={
                "warps": flagged["unwrapped"],
                "functions": sorted(
                    {s.function for s in evidence.plan.scopes if not s.is_kernel_entry}
                ),
            },
        )
    if flagged["stale"]:
        problem(
            f"{flagged['stale']} warps wrote with a caller's cursor while a function it "
            "called held it: move the probe out of the lambda passed to that function",
            Action.MOVE,
            measured={"warps": flagged["stale"]},
        )
    if probe.entry:
        seen = {}
        for gpu, w in warps.items():
            launches, n = np.unique(w["launches"], return_counts=True)
            seen[gpu] = {str(int(k)): int(v) for k, v in zip(launches, n, strict=True)}
        if any(len(counts) > 1 for counts in seen.values()):
            problem(
                "warps saw different numbers of launches: `entry` does not run exactly once "
                "per launch on every thread",
                Action.FIX_INPUT,
                where="probe.json:/entry",
                measured={"warps_by_launches": seen},
            )

    summary = {
        "total": _total(warps),
        "unpaired": sum(unpaired.values()) + without_issue,
        "full_warps": n_full,
        "warps_without_exit_anchor": n_cut,
        "never_executed": never,
        "out_of_order": backwards,
        "unknown": unknown,
        "unwrapped_warps": flagged["unwrapped"],
        "stale_warps": flagged["stale"],
    }
    if any(p.who == "user" for p in found):
        then = (
            "Stop and show the user the problems marked who: user; changing probe.json will "
            "not fix them."
        )
    else:
        then = "Change probe.json as each problem says and call again."
        if never and probe.entry:
            then += " Check also that the specialisation `entry` names runs in this call."
    return summary, found, then


def _records_problem(found: list[Problem]) -> Callable[..., None]:
    def add(what: str, action: Action, who: Who = "agent", **fields: Any) -> None:
        found.append(_problem(Check.RECORDS, what, action, who, **fields))

    return add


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


def _site_of(plan: InjectionPlan, tag: int) -> str:
    """Which probe wrote a record: its place and what it marks."""
    for site in plan.sites:
        if site.id == tag & ~TAG_END:
            marks = ", ".join(f"{m.kind.value} {m.ref}" for m in site.marks)
            return f"{site.file}:{site.line} ({marks})"
    return f"unknown id {tag:#x}"


def _total(warps: Mapping[str, np.ndarray]) -> int:
    return sum(int(w["records"].sum()) for w in warps.values())


def _listed(warps: Mapping[str, np.ndarray], by: str | None) -> list[dict[str, int | str]]:
    """The first few warps, or the ones with the most of `by`: GPU, CTA, warp (and `by`)."""
    rows = [(gpu, w) for gpu, ws in warps.items() for w in ws]
    if by:
        rows.sort(key=lambda row: -int(row[1][by]))
    return [
        {
            "gpu": gpu,
            "cta": int(w["cta"]),
            "warp": int(w["warp"]),
            **({by: int(w[by])} if by else {}),
        }
        for gpu, w in rows[:_SHOWN]
    ]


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


# --- overhead ---------------------------------------------------------------


@_blocking
def overhead(evidence: Evidence) -> _Found:
    """The kernel's steady-state duration changed by less than the limit, in either direction.

    Until the kernel's own times from the collector are wired in (PR 08), what is compared is
    the time of the whole `call` (UI 1.7, `"basis": "call"`), which anything
    else in `call` dilutes. The median of each build's two timed runs is
    compared; the original's own drift is the difference between its two
    runs, and when that alone is beyond the limit the kernel varies too much
    to tell anything.
    """
    by_gpu = {}
    for gpu in sorted(evidence.original[0]):
        orig = [_timed(run[gpu], evidence.warmup) for run in evidence.original]
        inst = [_timed(run[gpu], evidence.warmup) for run in evidence.instrumented]
        orig_us, inst_us = (
            float(np.median(np.concatenate(orig))),
            float(np.median(np.concatenate(inst))),
        )
        by_gpu[gpu] = {
            "orig_median_us": round(orig_us, 1),
            "inst_median_us": round(inst_us, 1),
            "overhead_pct": round((inst_us / orig_us - 1) * 100, 2),
            "orig_drift_pct": round((np.median(orig[1]) / np.median(orig[0]) - 1) * 100, 2),
        }
    worst = max(by_gpu.values(), key=lambda row: abs(row["overhead_pct"]))
    drift = max(by_gpu.values(), key=lambda row: abs(row["orig_drift_pct"]))
    summary = {
        "limit_pct": LIMIT_PCT,
        "basis": "call",
        "overhead_pct": worst["overhead_pct"],
        "orig_drift_pct": drift["orig_drift_pct"],
        "by_gpu": by_gpu,
    }
    if abs(drift["orig_drift_pct"]) > LIMIT_PCT:
        problem = _problem(
            Check.OVERHEAD,
            f"the original's two runs differ by {drift['orig_drift_pct']:+.1f}%, more than the "
            f"±{LIMIT_PCT:g}% limit: the kernel varies too much to measure the probes' cost",
            Action.NONE,
            "user",
            measured={"by_gpu": by_gpu},
        )
        return summary, [problem], "Stop and show the user how much the kernel itself varies."
    if abs(worst["overhead_pct"]) <= LIMIT_PCT:
        return summary, [], ""
    longer = "longer" if worst["overhead_pct"] > 0 else "shorter"
    problem = _problem(
        Check.OVERHEAD,
        f"calls of the instrumented build took {abs(worst['overhead_pct']):.1f}% {longer} than the "
        f"original's; the limit is ±{LIMIT_PCT:g}%",
        Action.REMOVE,
        "agent",
        measured={
            "by_gpu": by_gpu,
            "basis": "call",
            "records_by_declaration": _busiest(evidence, evidence.records),
            "async_with_slot": [op.name for op in evidence.probe.async_ops if op.slot],
            **_ctas(evidence.records),
        },
    )
    then = (
        "Which probe costs the most cannot be read off the record counts: a probe's cost is not "
        "proportional to how often it records. Remove one region or async operation from "
        "probe.json at a time and call again to see which one the overhead goes with; then "
        "widen it (around its loop instead of inside) or leave it out. Recording a `slot` costs "
        "more than not. Part of the overhead is a fixed cost per CTA for opening and closing its "
        "records, which no choice of probes removes: a kernel of many short CTAs pays more of it."
    )
    return summary, [problem], then


def _timed(process: Process, warmup: int) -> np.ndarray:
    return np.asarray(process.result["call_us"][warmup:], float)


def _ctas(gpus: Mapping[str, Timeline]) -> dict[str, Any]:
    """How many CTAs started and how long one took: what the fixed cost per CTA scales with."""
    spans = []
    for t in gpus.values():
        w = t.warps
        if len(w):
            ctas, at = np.unique(w["cta"], return_inverse=True)
            start = np.full(len(ctas), np.inf)
            end = np.full(len(ctas), -np.inf)
            np.minimum.at(start, at.ravel(), w["start"])
            np.maximum.at(end, at.ravel(), w["end"])
            spans.append(end - start)
    if not spans:
        return {}
    every = np.concatenate(spans)
    return {
        "ctas_started": int(len(every)),
        "cta_median_us": round(float(np.median(every)) / 1e3, 2),
    }


def structure(evidence: Evidence) -> CheckResult:
    """The main instructions are equal in number before and after."""
    raise NotImplementedError("checks.structure is not implemented yet")


def occupancy(evidence: Evidence) -> CheckResult:
    """Each SM still fits as many CTAs as before."""
    raise NotImplementedError("checks.occupancy is not implemented yet")


# The blocking checks the pipeline runs, in order. A check is listed here by
# the change that implements it, and no call may pass before all five are.
CHECKS: tuple[Callable[[Evidence], CheckResult], ...] = tuple(_registered)


def stack_flags(evidence: Evidence) -> tuple[dict[str, Any], ...]:
    """Stack reads and writes the instrumented build added inside hot loops.

    Reported on two levels: on a probe itself (attributed to its region), or
    elsewhere (count, whether in a loop, between which two probes).
    """
    raise NotImplementedError("checks.stack_flags is not implemented yet")
