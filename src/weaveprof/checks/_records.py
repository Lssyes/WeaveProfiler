"""The records check (Spec 4.4; UI appendix 29, 30, 47, 48)."""

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from weaveprof.checks._common import (
    _SHOWN,
    Evidence,
    _blocking,
    _busiest,
    _declared,
    _executions,
    _Found,
    _loops,
    _problem,
)
from weaveprof.formats.feedback import Problem
from weaveprof.formats.records import TAG_END
from weaveprof.formats.vocab import Action, Check, Who
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import Timeline


@_blocking
def records(evidence: Evidence) -> _Found:
    """Every begin has an end, no segment is full, every started warp has both anchors,
    and everything declared in probe.json executed at least once.

    Also fails on what the recorder flags in a segment's header: a call it saw
    that was not wrapped, a caller writing while a callee held its cursor (UI
    appendix 29, 30); on records out of time order, on ids this build did not
    plant; and, when probe.json names an `entry`, on warps that saw different
    numbers of launches. Counted over all GPUs of the call.

    Also: the recorded launch's grid and block against the constants the
    build was made for; and, for an async operation with a `slot`, two issues
    on one slot of a CTA with no wait on it ending in between (a slot is
    refilled only after it was waited for). Without a `slot` that cannot be
    told, and an issue point that looks like it runs too often is only marked.
    """
    probe, gpus = evidence.probe, evidence.records
    found: list[Problem] = []
    problem = _records_problem(found)
    warps = {gpu: t.warps for gpu, t in gpus.items()}
    flagged = {
        key: sum(int(w[key].sum()) for w in warps.values()) for key in ("unwrapped", "stale")
    }
    # Records a flagged warp's callee wrote over can fail to pair, or come out of order.
    after_flag = (
        " (this may follow from the unwrapped call or stale cursor also reported)"
        if any(flagged.values())
        else ""
    )
    for gpu, t in gpus.items():
        _launch_shape(problem, gpu, t)

    full = {gpu: w[w["lost"] > 0] for gpu, w in warps.items()}
    n_full = sum(len(w) for w in full.values())
    never = []
    for ref, label in _declared(probe):
        if not any(_executions(t, ref) for t in gpus.values()):
            never.append(ref)
            if n_full:  # its records may just be among those lost: said with the full segments
                continue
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
                f"{unpaired[ref]} begin or end records of {label} did not pair up{after_flag}",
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
                f"{n} waits on {op.name!r} have no issue to pair with in their CTA; if the "
                "issue happens in another CTA (cluster multicast), the operation cannot be "
                "paired yet: leave it out",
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
    back_to_back = 0
    for index, op in enumerate(probe.async_ops):
        ref = f"/async/{index}"
        n = sum(t.back_to_back_issues.get(ref, 0) for t in gpus.values())
        if op.slot and n:
            back_to_back += n
            problem(
                f"{n} issues of {op.name!r} came right after another issue on the same slot "
                "with no wait on it ending in between: the issue point runs more often than "
                "the slot is filled; or a place that waits for it is not declared in `wait` "
                "(such as a first wait before the main loop); or `slot` does not tell the "
                "slots apart (a phase bit instead of the stage)",
                Action.MOVE,
                where=f"probe.json:{ref}/issue",
                measured={
                    "back_to_back": n,
                    "issued": sum(_executions(t, f"{ref}/issue") for t in gpus.values()),
                    "issued_per_cta": _spread(_per(gpus, ref, "issue")),
                    "waits_per_warp": _spread(_per(gpus, ref, "wait", len(op.wait))),
                    "issue_loops": _loops(evidence.plan, f"{ref}/issue"),
                },
            )
    backwards = sum(t.out_of_order for t in gpus.values())
    if backwards:
        first = next(t.first_out_of_order for t in gpus.values() if t.first_out_of_order)
        problem(
            f"{backwards} records are earlier than the record before them in the same "
            "warp: usually a call the tool did not see, so put the region around the call"
            + after_flag,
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

    if n_full:
        lost = sum(int(w["lost"].sum()) for w in full.values())
        # The agent cannot change the capacity: the tool sizes it from the counting run, with
        # room to spare. A segment that still fills held a probe that recorded far more often
        # than in the counting run, most likely one in a loop that turns until something is ready.
        none = (
            "; declarations without records may only have lost theirs: look again once no "
            "segment is full"
            if never
            else ""
        )
        problem(
            f"{n_full} warps filled their part of the record buffer and lost {lost} records. "
            "The buffer was sized from the counting run with room to spare, so a probe recorded "
            "far more often in this run than in that one: most likely one inside a loop that "
            "turns until something is ready. Move it out of that loop" + none,
            Action.WIDEN,
            measured={
                "records": _total(warps),
                "full_warps": n_full,
                "most_lost": _listed(full, "lost"),
                "most_records": _busiest(evidence, gpus),
                **({"no_records": [f"probe.json:{ref}" for ref in never]} if never else {}),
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
        "back_to_back_issues": back_to_back,
        "flags": _issued_more_often(evidence),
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


def _launch_shape(problem: Callable[..., None], gpu: str, t: Timeline) -> None:
    """The recorded launch against the build's constants. More warps a block than
    built for: a warp writes into the next CTA's segment. More warps than segments:
    the rest record nothing. Neither shows anywhere else. Fewer is harmless."""
    if not all(t.grid) or not all(t.block):
        return  # the recorder did not write them: nothing was recorded
    per_cta = -(-math.prod(t.block) // 32)
    if per_cta > t.warps_per_cta:
        problem(
            f"the recorded launch has blocks of {per_cta} warps, but the build was made for "
            f"{t.warps_per_cta}: warps wrote into other warps' segments",
            Action.NONE,
            "user",
            measured={
                "gpu": gpu,
                "block": list(t.block),
                "warps_per_cta": per_cta,
                "built_for": t.warps_per_cta,
            },
        )
    elif math.prod(t.grid) * t.warps_per_cta > t.n_segments:
        problem(
            f"the recorded launch has {math.prod(t.grid) * t.warps_per_cta} warps, but the "
            f"build mapped {t.n_segments} segments: the warps beyond them recorded nothing",
            Action.NONE,
            "user",
            measured={
                "gpu": gpu,
                "grid": list(t.grid),
                "warps": math.prod(t.grid) * t.warps_per_cta,
                "segments": t.n_segments,
            },
        )


def _per(gpus: Mapping[str, Timeline], ref: str, side: str, waits: int = 0) -> np.ndarray:
    """Issues of an async operation per CTA, or its waits (all wait points) per warp."""
    counts = []
    for t in gpus.values():
        if side == "issue":
            issue = t.issues.get(ref)
            if issue is not None and len(issue):
                counts.append(np.unique(issue["segment"] // t.warps_per_cta, return_counts=True)[1])
        else:
            found = [
                t.spans[f"{ref}/wait/{j}"] for j in range(waits) if f"{ref}/wait/{j}" in t.spans
            ]
            segments = np.concatenate([span["segment"] for span in found]) if found else []
            if len(segments):
                counts.append(np.unique(segments, return_counts=True)[1])
    return np.concatenate(counts) if counts else np.zeros(0, np.int64)


def _spread(counts: np.ndarray) -> dict[str, float] | None:
    if not len(counts):
        return None
    median = float(np.median(counts))
    return {
        "min": int(counts.min()),
        "median": int(median) if median.is_integer() else median,
        "max": int(counts.max()),
    }


def _issued_more_often(evidence: Evidence) -> list[dict[str, Any]]:
    """Async operations without a `slot` whose issue point looks like it runs too
    often: issues per CTA a whole multiple (2 or more) of waits per warp, and a loop
    around the issue point that is not around any wait point. Marked, not failed:
    consumers taking turns look the same, and some issue points belong in a loop."""
    marked = []
    for index, op in enumerate(evidence.probe.async_ops):
        ref = f"/async/{index}"
        if op.slot:
            continue
        issue_ctas = _per(evidence.records, ref, "issue")
        wait_warps = _per(evidence.records, ref, "wait", len(op.wait))
        if not len(issue_ctas) or not len(wait_warps):
            continue
        issued, waited = float(np.median(issue_ctas)), float(np.median(wait_warps))
        around_wait = {
            tuple(loop)
            for j in range(len(op.wait))
            for loop in _loops(evidence.plan, f"{ref}/wait/{j}")
        }
        only = [
            loop for loop in _loops(evidence.plan, f"{ref}/issue") if tuple(loop) not in around_wait
        ]
        if (
            waited
            and issued.is_integer()
            and issued % waited == 0
            and issued // waited >= 2
            and only
        ):
            marked.append(
                {
                    "flag": "issued_more_often_than_waited",
                    "declaration": f"probe.json:{ref}/issue",
                    "issued_per_cta": int(issued),
                    "waits_per_warp": int(waited),
                    "loops_around_the_issue_only": only,
                }
            )
    return marked


def _records_problem(found: list[Problem]) -> Callable[..., None]:
    def add(what: str, action: Action, who: Who = "agent", **fields: Any) -> None:
        found.append(_problem(Check.RECORDS, what, action, who, **fields))

    return add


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
