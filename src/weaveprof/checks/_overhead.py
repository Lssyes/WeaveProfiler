"""The overhead check (UI 1.7; appendix 49)."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from weaveprof.checks._common import (
    Evidence,
    Process,
    _absent,
    _blocking,
    _declared,
    _executions,
    _Found,
    _loops,
    _problem,
)
from weaveprof.formats.vocab import Action, Check
from weaveprof.model import Timeline

LIMIT_PCT = 10.0  # how far the kernel's time may move either way (Spec 4.4)
# How far the original's two runs may differ before nothing is judged: half the limit
# (review 15 recheck), so that its drift can move the verdict by at most that much.
DRIFT_LIMIT_PCT = LIMIT_PCT / 2


@_blocking
def overhead(evidence: Evidence) -> _Found:
    """The kernel's steady-state duration changed by less than the limit, in either direction.

    With the collector's trace (UI 1.7, `"basis": "kernel"`) the profiled kernel's own
    durations are compared; without it the time of the whole `call` (`"basis": "call"`),
    which anything else in `call` dilutes. The call times are reported either way. The
    median of each build's two timed runs is compared; the original's own drift is the
    difference between its two runs, and when that alone is beyond half the limit the
    kernel varies too much to tell anything. The instrumented build fails only when it is
    beyond the limit against each original run on its own as well: an original that
    drifts would otherwise decide which side of the limit is measured.
    """
    missing = _absent(evidence, Check.OVERHEAD)
    if missing:
        unknown = {"limit_pct": LIMIT_PCT, "basis": "call", "overhead_pct": None}
        return unknown, missing, "A run ended early or lost a GPU: read that run's run.log."
    runs = (*evidence.original, *evidence.instrumented)
    kernel = all(p.kernel_ns is not None and len(p.kernel_ns) for r in runs for p in r.values())
    basis = "kernel" if kernel else "call"
    by_gpu = _compare(evidence, basis)
    calls = by_gpu if basis == "call" else _compare(evidence, "call")
    worst = max(by_gpu.values(), key=lambda row: abs(row["overhead_pct"]))
    drift = max(by_gpu.values(), key=lambda row: abs(row["orig_drift_pct"]))
    summary = {
        "limit_pct": LIMIT_PCT,
        "drift_limit_pct": DRIFT_LIMIT_PCT,
        "basis": basis,
        "overhead_pct": worst["overhead_pct"],
        "orig_drift_pct": drift["orig_drift_pct"],
        "call_overhead_pct": max((r["overhead_pct"] for r in calls.values()), key=abs),
        "by_gpu": by_gpu,
    }
    if basis == "kernel":
        summary["call_by_gpu"] = calls
    if abs(drift["orig_drift_pct"]) > DRIFT_LIMIT_PCT:
        problem = _problem(
            Check.OVERHEAD,
            f"the original's two runs differ by {drift['orig_drift_pct']:+.1f}%, more than "
            f"±{DRIFT_LIMIT_PCT:g}% (half the limit): the kernel varies too much to measure "
            "the probes' cost",
            Action.NONE,
            "user",
            measured={"by_gpu": by_gpu, "basis": basis},
        )
        return summary, [problem], "Stop and show the user how much the kernel itself varies."
    beyond = [
        row for row in by_gpu.values() if min(map(abs, row["against_each_run_pct"])) > LIMIT_PCT
    ]
    if not beyond:
        return summary, [], ""
    worst = max(beyond, key=lambda row: abs(row["overhead_pct"]))
    longer = "longer" if worst["overhead_pct"] > 0 else "shorter"
    ctas = _ctas(evidence.records)
    problem = _problem(
        Check.OVERHEAD,
        f"{'the kernel' if basis == 'kernel' else 'calls'} of the instrumented build took "
        f"{abs(worst['overhead_pct']):.1f}% {longer} than the original's; the limit is "
        f"±{LIMIT_PCT:g}%",
        Action.REMOVE,
        "agent",
        measured={
            "by_gpu": by_gpu,
            "basis": basis,
            **ctas,
            "declarations": _declarations(evidence, ctas.get("ctas_started")),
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


def _declarations(evidence: Evidence, ctas: int | None) -> list[dict[str, Any]]:
    """Each declaration in probe.json's order (not by how much it records: that is not
    what costs time), with what bears on its cost: the loops around it, whether it
    records a `slot`, and how often a CTA runs it."""
    rows = []
    for ref, _ in _declared(evidence.probe):
        executions = sum(_executions(t, ref) for t in evidence.records.values())
        is_async = ref.startswith("/async/")
        op = evidence.probe.async_ops[int(ref.split("/")[2])] if is_async else None
        rows.append(
            {
                "declaration": f"probe.json:{ref}",
                "loops": len(_loops(evidence.plan, ref)),
                "slot": bool(op and op.slot),
                "per_cta": round(executions / ctas, 1) if ctas else None,
            }
        )
    return rows


def _compare(evidence: Evidence, basis: str) -> dict[str, dict[str, Any]]:
    """Per GPU: each build's median over its two runs (us), the overhead, the
    original's drift, and the instrumented median against each original run."""
    by_gpu = {}
    for gpu in sorted(evidence.original[0]):
        orig = [_timed(run[gpu], evidence.warmup, basis) for run in evidence.original]
        inst = [_timed(run[gpu], evidence.warmup, basis) for run in evidence.instrumented]
        orig_us = float(np.median(np.concatenate(orig)))
        inst_us = float(np.median(np.concatenate(inst)))
        by_gpu[gpu] = {
            "orig_median_us": round(orig_us, 1),
            "inst_median_us": round(inst_us, 1),
            "overhead_pct": round((inst_us / orig_us - 1) * 100, 2),
            "orig_drift_pct": _pct(float(np.median(orig[1])), float(np.median(orig[0]))),
            "against_each_run_pct": [_pct(inst_us, float(np.median(o))) for o in orig],
        }
    return by_gpu


def _pct(after: float, before: float) -> float:
    return round((after / before - 1) * 100, 2)


def _timed(process: Process, warmup: int, basis: str = "call") -> np.ndarray:
    """The timed calls' times (us), or the profiled kernel's in them: the trace
    covers the timed calls only, so nothing of it is warm-up."""
    if basis == "kernel":
        return np.asarray(process.kernel_ns, float) / 1e3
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
