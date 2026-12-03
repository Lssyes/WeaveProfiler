"""Capability: turn raw records into a timeline and its numbers (Spec 4.1 item 5).

Responsible for: pairing the begin and end of each region; pairing each wait
of an async operation with its issue, within a warp and across warps;
grouping warps by the regions they actually executed; the software metrics
of the summary.
Not responsible for: judging the result (checks) or showing it (export).

Everything is array arithmetic: one kernel can write more than ten million
records. Metrics live in one table, name to function; adding a metric is
adding a function (Spec 9).

How records become times: each warp's records carry its SM's cycle counter;
its entry and exit anchors carry both the cycle counter and the global
timer, so each warp gets its own straight line from cycles to nanoseconds.
Where the rate (ns per cycle) of a warp comes from, in this order:
1. its own two anchors;
2. without an exit anchor (its segment filled up, or the kernel stopped it):
   the warps of one SM read one cycle counter, so the entry anchors of all
   warps that started on its SM lie on one line, and its slope is the rate.
   Only with at least three of them, spread over at least 10 us (the global
   timer measured moved in 32 ns steps);
3. otherwise the median of the warps that got one of the two above, and the
   warp is counted as having an unreliable rate;
4. nothing measured at all: 1 ns per cycle, said as such.
Each warp keeps where its rate came from (`rate_from`); the summary counts them.

How a region pairs up: in one warp, a begin and the end right after it make
one execution. Anything else (a begin with no end, two begins in a row) is
counted as unpaired and left out. Regions nest but do not cross (UI 2.4
rule 7), which is what makes "the region a region is directly inside"
well defined.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.formats import records
from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, RecorderConstants, SiteKind
from weaveprof.model import (
    RATE_NONE,
    RATE_OTHERS,
    RATE_OWN,
    RATE_SM_FIT,
    CaptureData,
    Timeline,
)

END = 0x8000_0000
_FIRST = 3  # records 0..2 of a segment: header, entry anchor, its cycle counter
WARP = np.dtype(
    [
        ("segment", "<i8"),
        ("cta", "<i8"),
        ("warp", "<i8"),
        ("sm", "<i8"),
        ("start", "<f8"),
        ("end", "<f8"),
        ("closed", "?"),
        ("lost", "<i8"),
        ("records", "<i8"),
        ("launches", "<i8"),
        ("unwrapped", "?"),
        ("stale", "?"),
        ("start_cycles", "<i8"),
        ("rate", "<f8"),
        ("rate_from", "<i1"),
    ]
)
_FIT_MIN_WARPS = 3
_FIT_MIN_SPAN_NS = 10_000.0
SPAN = np.dtype(
    [("segment", "<i8"), ("start", "<f8"), ("end", "<f8"), ("slot", "<u4"), ("parent", "<i8")]
)
NEST = np.dtype(
    [("ref", "<i8"), ("segment", "<i8"), ("start", "<f8"), ("end", "<f8"), ("parent", "<i8")]
)
ISSUE = np.dtype([("segment", "<i8"), ("time", "<f8"), ("slot", "<u4")])
_PAIRS = {
    SiteKind.REGION_BEGIN: SiteKind.REGION_END,
    SiteKind.WAIT_BEGIN: SiteKind.WAIT_END,
}


def read_timeline(
    records_file: Path, constants: RecorderConstants, plan: InjectionPlan
) -> Timeline:
    """Decode one GPU's record buffer. Unpaired or out-of-order records are
    counted in the timeline, not raised: judging them is the records check's."""
    raw = records_file.read_bytes()
    buffer = records.split(raw, constants.segment_log2, constants.n_segments)
    return timeline_of(buffer, constants.warps_per_cta, plan)


def timeline_of(buffer: records.Buffer, warps_per_cta: int, plan: InjectionPlan) -> Timeline:
    opened = np.nonzero(buffer.state != 0)[0]
    flat = buffer.records.reshape(-1)
    size = buffer.records.shape[1]
    base = opened * size
    count = _record_count(buffer, opened)
    # Closed with its exit anchor: the last two records are the anchor and its cycle count. A
    # full segment is marked closed too, but has no room for them: its last records are probes.
    last = base + np.maximum(count - 1, 2)
    closed = (
        (count >= _FIRST + 2)
        & (flat["tag"][last - 1] == records.TAG_CLOSE)
        & (flat["tag"][last] == records.TAG_CLOCK)
    )
    # Each warp's line from cycles to ns: the entry anchor and, if there is one, the exit anchor.
    # The global timer counts ns since the epoch (about 1.8e18): subtract the earliest entry as
    # integers first, or a float64 would keep it only to the nearest 256 ns.
    wall0 = flat["clock"][base + 1].astype(np.int64)
    origin = wall0.min() if len(opened) else 0
    t0 = (wall0 - origin).astype(np.float64)
    t1 = np.where(closed, flat["clock"][last - 1].astype(np.int64) - origin, 0).astype(np.float64)
    c0 = flat["clock"][base + 2].astype(np.int64)
    c1 = np.where(closed, flat["clock"][last], 0).astype(np.int64)
    sm = flat["aux"][base + 1].astype(np.int64)
    rate, rate_from = _rates(closed, t0, t1, c0, c1, sm)
    # The probes' records, all warps after one another, in each warp's order.
    stop = np.where(closed, count - 2, count)
    lengths = np.maximum(stop - _FIRST, 0)
    row = np.repeat(np.arange(len(opened)), lengths)
    offset = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    chosen = flat[base[row] + _FIRST + offset]
    cycles = chosen["clock"].astype(np.int64)
    time = t0[row] + (cycles - c0[row]) * rate[row]
    tags = chosen["tag"]
    same = row[1:] == row[:-1]
    backwards = np.nonzero((np.diff(cycles) < 0) & same)[0]
    first_out_of_order = (
        (int(tags[backwards[0]]), int(tags[backwards[0] + 1])) if len(backwards) else None
    )
    warps = np.zeros(len(opened), WARP)
    warps["segment"] = opened
    warps["cta"], warps["warp"] = opened // warps_per_cta, opened % warps_per_cta
    warps["sm"] = sm
    warps["start"] = t0
    end_cycles = np.where(closed, c1, flat["clock"][last].astype(np.int64))
    warps["end"] = np.where(closed, t1, t0 + (end_cycles - c0) * rate)
    warps["closed"], warps["lost"], warps["records"] = closed, buffer.lost[opened], lengths
    warps["launches"] = buffer.launches[opened]
    warps["unwrapped"], warps["stale"] = buffer.unwrapped[opened], buffer.stale[opened]
    warps["start_cycles"], warps["rate"], warps["rate_from"] = c0, rate, rate_from

    tag_of = {
        (mark.ref, mark.kind): site.id | (0 if site.before else END)
        for site in plan.sites
        for mark in site.marks
    }
    spans, unpaired, nested, refs = {}, {}, [], []
    for (ref, kind), begin in sorted(tag_of.items()):
        if kind not in _PAIRS:
            continue
        pairs, lost = _pair(tags, begin, tag_of[(ref, _PAIRS[kind])], row)
        span = np.zeros(len(pairs), SPAN)
        span["segment"] = opened[row[pairs[:, 0]]]
        span["start"], span["end"] = time[pairs[:, 0]], time[pairs[:, 1]]
        span["slot"] = chosen["aux"][pairs[:, 0]]
        span["parent"] = -1
        spans[ref], unpaired[ref] = span, lost
        if kind == SiteKind.REGION_BEGIN:
            nested.append((len(refs), pairs, span))
            refs.append(ref)
    table = _nest(nested)
    for index, ref in enumerate(refs):
        spans[ref]["parent"] = table["parent"][table["ref"] == index]
    unknown = int((~np.isin(tags, np.fromiter(tag_of.values(), np.uint32, len(tag_of)))).sum())
    issues = {}
    for (ref, kind), tag in sorted(tag_of.items()):
        if kind == SiteKind.ISSUE:
            hit = np.nonzero(tags == tag)[0]
            issue = np.zeros(len(hit), ISSUE)
            issue["segment"], issue["time"] = opened[row[hit]], time[hit]
            issue["slot"] = chosen["aux"][hit]
            issues[ref.rsplit("/", 1)[0]] = issue
    waits_without_issue, back_to_back = {}, {}
    for op in sorted({ref.split("/wait/")[0] for ref in spans if "/wait/" in ref} | set(issues)):
        waits, issue = _waits_of(spans, op), issues.get(op, np.zeros(0, ISSUE))
        waits_without_issue[op] = int(_beyond_issues(waits, issue, warps_per_cta).sum())
        back_to_back[op] = _back_to_back(issue, waits, warps_per_cta)
    return Timeline(
        warps_per_cta,
        warps,
        spans,
        table,
        tuple(refs),
        issues,
        unpaired,
        len(backwards),
        unknown,
        waits_without_issue,
        first_out_of_order,
        back_to_back,
        buffer.grid,
        buffer.block,
        len(buffer.state),
        buffer.dynamic_shared if any(buffer.grid) else None,
    )


def _waits_of(spans: dict[str, np.ndarray], op: str) -> np.ndarray:
    """All waits on one async operation, from all its wait points, in time order in each warp."""
    found = [span for ref, span in spans.items() if ref.startswith(op + "/wait/")]
    waits = np.concatenate(found) if found else np.zeros(0, SPAN)
    return waits[np.lexsort((waits["start"], waits["segment"]))]


def _beyond_issues(waits: np.ndarray, issue: np.ndarray, warps_per_cta: int) -> np.ndarray:
    """Which waits have no issue to pair with: a warp's k-th wait on slot s, when its
    CTA issued fewer than k on s. `waits` in time order within each warp."""
    issued = _counts(
        _key(issue["segment"] // warps_per_cta, issue["slot"]),
        _key(waits["segment"] // warps_per_cta, waits["slot"]),
    )
    return _rank_within(_key(waits["segment"], waits["slot"])) >= issued


def _back_to_back(issue: np.ndarray, waits: np.ndarray, warps_per_cta: int) -> int:
    """Issues on a slot of a CTA that come right after another issue on that slot, with
    no wait on it ending in between. A slot is refilled only once it was waited for, so
    with a declared `slot` this is an issue point that runs more often than the slot is
    filled. Issue and wait times are on different warps' lines: a wait ending at the
    very time of the issue counts as before it."""
    cta = np.concatenate([issue["segment"], waits["segment"]]) // warps_per_cta
    slot = np.concatenate([issue["slot"], waits["slot"]]).astype(np.int64)
    time = np.concatenate([issue["time"], waits["end"]])
    is_issue = np.concatenate([np.ones(len(issue), bool), np.zeros(len(waits), bool)])
    order = np.lexsort((is_issue, time, slot, cta))
    kind, cta, slot = is_issue[order], cta[order], slot[order]
    same = (cta[1:] == cta[:-1]) & (slot[1:] == slot[:-1])
    return int((kind[1:] & kind[:-1] & same).sum())


def _rates(closed, t0, t1, c0, c1, sm) -> tuple[np.ndarray, np.ndarray]:
    """Each warp's ns per cycle and where it came from (see the module's description)."""
    rate = np.full(len(t0), 1.0)
    rate_from = np.full(len(t0), RATE_NONE, np.int8)
    own = closed & (c1 > c0)
    rate[own] = (t1 - t0)[own] / (c1 - c0)[own]
    rate_from[own] = RATE_OWN
    fit, reliable = _sm_rates(sm, t0, c0)
    use = ~own & reliable
    rate[use], rate_from[use] = fit[use], RATE_SM_FIT
    known = rate_from <= RATE_SM_FIT
    if known.any() and (~known).any():
        rate[~known], rate_from[~known] = np.median(rate[known]), RATE_OTHERS
    return rate, rate_from


def _sm_rates(sm: np.ndarray, t: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per warp: the slope of its SM's line through the entry anchors of all warps that
    started there (global time in ns against cycles), and whether there were enough of
    them, far enough apart, to trust it."""
    if not len(sm):
        return np.zeros(0), np.zeros(0, bool)
    ids, at = np.unique(sm, return_inverse=True)
    at = at.ravel()
    n = np.bincount(at).astype(float)
    c = c.astype(float)
    dc = c - (np.bincount(at, c) / n)[at]
    dt = t - (np.bincount(at, t) / n)[at]
    sxx, sxy = np.bincount(at, dc * dc), np.bincount(at, dc * dt)
    slope = np.divide(sxy, sxx, out=np.full(len(ids), np.nan), where=sxx > 0)
    low, high = np.full(len(ids), np.inf), np.full(len(ids), -np.inf)
    np.minimum.at(low, at, t)
    np.maximum.at(high, at, t)
    reliable = (n >= _FIT_MIN_WARPS) & (high - low >= _FIT_MIN_SPAN_NS) & (slope > 0)
    return slope[at], reliable[at]


def _record_count(buffer: records.Buffer, opened: np.ndarray) -> np.ndarray:
    """Where each opened warp's records end. A closed segment's header says so. A
    segment left open (the kernel stopped by trap or exit) still holds the count
    of its last hand-over or opening; the buffer was cleared before the call, so
    its records end at the first all-zero one (probe ids start at 1)."""
    count = buffer.count[opened].astype(np.int64)
    for i in np.nonzero(buffer.state[opened] == records.STATE_OPEN)[0]:
        rows = buffer.records[opened[i]]
        empty = np.nonzero((rows["tag"][count[i] :] == 0) & (rows["clock"][count[i] :] == 0))[0]
        count[i] += empty[0] if len(empty) else len(rows) - count[i]
    return count


def _pair(tags: np.ndarray, begin: int, end: int, row: np.ndarray) -> tuple[np.ndarray, int]:
    """Positions of (begin, end) records that make an execution, and how many were left over."""
    at = np.nonzero((tags == begin) | (tags == end))[0]
    is_end = tags[at] == end
    ok = ~is_end[:-1] & is_end[1:] & (row[at[:-1]] == row[at[1:]])
    first = np.nonzero(ok)[0]
    return np.stack([at[first], at[first + 1]], axis=1), int(len(at) - 2 * len(first))


def _nest(nested: list[tuple[int, np.ndarray, np.ndarray]]) -> np.ndarray:
    """All region executions in one table, each with the row of the execution
    it is directly inside. Several may share a begin or an end record (UI 2.5):
    then the longer one is the outer one."""
    if not nested:
        return np.zeros(0, NEST)
    table = np.concatenate([np.zeros(len(span), NEST) for _, _, span in nested])
    table["ref"] = np.concatenate([np.full(len(span), ref) for ref, _, span in nested])
    for field in ("segment", "start", "end"):
        table[field] = np.concatenate([span[field] for _, _, span in nested])
    opens = np.concatenate([pairs[:, 0] for _, pairs, _ in nested])
    closes = np.concatenate([pairs[:, 1] for _, pairs, _ in nested])
    n = len(table)
    # Events in record order; at one record, outer begins first and inner ends first.
    # Two executions meet at one record only when they share a probe (UI 2.5): on a
    # shared begin the one that closes later is outer, so begins sort by -close; on a
    # shared end the one that opened later is inner, so ends sort by -open.
    position = np.concatenate([opens, closes])
    kind = np.concatenate([np.zeros(n), np.ones(n)])
    tie = np.concatenate([-closes, -opens])
    order = np.lexsort((tie, kind, position))
    step = np.where(order < n, 1, -1)
    depth_before = np.cumsum(step) - step
    rank = np.empty(2 * n, np.int64)
    rank[order] = np.arange(2 * n)
    depth = depth_before[rank[:n]]
    table["parent"] = -1
    for level in range(1, int(depth.max(initial=0)) + 1):
        inner, outer = np.nonzero(depth == level)[0], np.nonzero(depth == level - 1)[0]
        outer = outer[np.argsort(rank[outer])]
        found = np.searchsorted(rank[outer], rank[inner]) - 1
        table["parent"][inner] = np.where(found >= 0, outer[np.maximum(found, 0)], -1)
    return table


@dataclass
class _Facts:
    """What every metric works from: the timeline, the inputs, and the groups."""

    timeline: Timeline
    plan: InjectionPlan
    probe: ProbeSpec
    group_of_warp: dict[int, str]
    warp_time: np.ndarray  # per row of timeline.warps: end - start
    hardware: np.ndarray | None = None  # aligned samples (`align_hardware`), or None


def summarize(
    timeline: Timeline,
    plan: InjectionPlan,
    probe: ProbeSpec,
    capture: CaptureData | None,
    hardware: np.ndarray | None = None,
) -> dict[str, Any]:
    """What summary.json says about one GPU from its records (UI 4.2): the
    kernel's window, the groups of warps, each region, each async operation,
    and the SMs. Times and checks come from elsewhere; given this GPU's hardware
    samples aligned to the records (`align_hardware`), each region also gets the
    curves while it ran (`region_hardware`)."""
    facts = _Facts(
        timeline,
        plan,
        probe,
        _groups(timeline, probe),
        timeline.warps["end"] - timeline.warps["start"],
        hardware,
    )
    return {name: metric(facts) for name, metric in METRICS.items()}


ALIGN_LIMIT_PCT = 1.0  # beyond this, the curves are not placed on the records' axis (PR 14)


def align_hardware(
    timeline: Timeline, window_ns: tuple[int, int] | None, samples: np.ndarray | None, source: str
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """One GPU's hardware samples on the records' time axis (ns from the first warp's
    start), within the kernel's window, and summary.json's `hardware` part for it.

    The records' clock is the GPU's global timer; the samples and the kernel's launch are
    on the collector's clock. The two differ by a constant: the kernel's start on the
    collector's clock is taken as the first warp's start. How well that holds is
    checked at the other end: the kernel's duration against the records' window. Beyond
    ALIGN_LIMIT_PCT of the kernel's duration the samples are not placed, and why is said.
    Nothing is stretched, only moved.
    """
    block: dict[str, Any] = {"available": False, "source": source}
    if samples is None:
        block["why"] = "no hardware samples for this GPU"
        return None, block
    if window_ns is None:
        block["why"] = "the profiled launch is not in the collector's trace"
        return None, block
    start, end = window_ns
    span = end - start
    last = float(timeline.warps["end"].max()) if len(timeline.warps) else 0.0
    error = abs(span - last) / span * 100 if span > 0 else float("inf")
    block["alignment_error_pct"] = round(error, 3)
    if error > ALIGN_LIMIT_PCT:
        block["why"] = (
            f"the records' window and the kernel's duration differ by {error:.2f}% of the "
            f"kernel's duration, more than {ALIGN_LIMIT_PCT:g}%: the curves are not placed"
        )
        return None, block
    t = samples["time"] - start
    inside = (t >= 0) & (t <= span)
    if not inside.any():  # PR 14c, S3: one of four GPUs had none in its window
        if len(t) and t.min() < 0 < t.max():  # on both sides: the sampling stopped in between
            where = (
                f"samples lie both before and after it ({int(t.min())} to {int(t.max())} ns from "
                "the kernel's start): the sampling had a gap over this stretch"
            )
        elif len(t):
            where = f"its {len(t)} samples lie from {int(t.min())} to {int(t.max())} ns from it"
        else:
            where = "this GPU has no sample at all"
        block["why"] = (
            f"not collected: no sample falls in the kernel's window (0 to {span} ns): {where}"
        )
        block["samples_in_window"] = 0
        block["not_collected"] = True  # as a GPU with no metrics at all: code 2 (review 27)
        return None, block
    aligned = samples[inside].copy()
    aligned["time"] = t[inside]
    block.update(available=True, samples_in_window=int(inside.sum()))
    block["curves"] = {
        name: _curve_stats(aligned[name]) for name in aligned.dtype.names if name != "time"
    }
    return aligned, block


def region_hardware(timeline: Timeline, aligned: np.ndarray) -> dict[str, dict[str, Any]]:
    """Per region: each curve's mean while the region ran (question 3 of Spec 1).

    The curves are the whole GPU's; a region runs on some warps at a time. So each
    sample is weighted by the share of the region's warps that are inside it at that
    moment: weight = warps inside now / warps that ever run it. A region that no
    sample falls in gets None."""
    found = {}
    times = aligned["time"]
    curves = [name for name in aligned.dtype.names if name != "time"]
    for ref in timeline.refs:
        span = timeline.spans[ref]
        warps = len(np.unique(span["segment"]))
        if not warps:
            found[ref] = {name: None for name in curves}
            continue
        starts, ends = np.sort(span["start"]), np.sort(span["end"])
        inside = np.searchsorted(starts, times, "right") - np.searchsorted(ends, times, "right")
        weight = inside / warps
        row = {}
        for name in curves:
            value = aligned[name]
            ok = ~np.isnan(value) & (weight > 0)
            total = weight[ok].sum()
            row[name] = round(float((weight[ok] * value[ok]).sum() / total), 1) if total else None
        found[ref] = row
    return found


def _curve_stats(values: np.ndarray) -> dict[str, float] | None:
    if not len(values) or np.isnan(values).all():
        return None
    return {"mean": round(float(np.nanmean(values)), 1), "peak": round(float(np.nanmax(values)), 1)}


def _groups(timeline: Timeline, probe: ProbeSpec) -> dict[int, str]:
    """Warp number in the CTA -> group name. Warps that executed the same set
    of regions, across all CTAs, are one group (UI 4.2 `groups`)."""
    done: dict[int, set[int]] = {w: set() for w in range(timeline.warps_per_cta)}
    for index, ref in enumerate(timeline.refs):
        for warp in np.unique(timeline.spans[ref]["segment"] % timeline.warps_per_cta):
            done[int(warp)].add(index)
    by_set: dict[frozenset, list[int]] = {}
    for warp, executed in done.items():
        by_set.setdefault(frozenset(executed), []).append(warp)
    names = {}
    for executed, warps in by_set.items():
        regions = [probe.regions[int(timeline.refs[i].rsplit("/", 1)[1])] for i in executed]
        roles = sorted({r.role for r in regions if r.role})
        name = (
            "+".join(roles) if roles else f"warps {_warp_list(warps)}" if executed else "(无阶段)"
        )
        names |= {warp: name for warp in warps}
    # Two groups with the same roles but different regions keep apart: add their warps.
    shared = [n for n in set(names.values()) if sum(names[w[0]] == n for w in by_set.values()) > 1]
    for warps in by_set.values():
        if names[warps[0]] in shared:
            names |= {warp: f"{names[warp]} (warps {_warp_list(warps)})" for warp in warps}
    return names


def _warp_list(warps) -> str:
    """[0, 1, 2, 5] -> "0-2,5"."""
    warps, parts, i = sorted(int(w) for w in warps), [], 0
    while i < len(warps):
        j = i
        while j + 1 < len(warps) and warps[j + 1] == warps[j] + 1:
            j += 1
        parts.append(str(warps[i]) if i == j else f"{warps[i]}-{warps[j]}")
        i = j + 1
    return ",".join(parts)


def _us(values: np.ndarray, q: float) -> float | None:
    return round(float(np.percentile(values, q)) / 1e3, 3) if len(values) else None


def _time_of(facts: _Facts, segments: np.ndarray) -> float:
    rows = np.isin(facts.timeline.warps["segment"], segments)
    return float(facts.warp_time[rows].sum())


def _kernel_window(facts: _Facts) -> list[float]:
    """From the earliest entry anchor to the latest exit, on the global timer."""
    end = facts.timeline.warps["end"]
    return [0.0, round(float(end.max()) / 1e3, 3) if len(end) else 0.0]


def _partial(facts: _Facts) -> dict | None:
    """When warps filled their segments: what the other numbers cover. A full warp's records
    stop where its segment filled, so the window, the regions' counts and times, the groups'
    shares and the SMs' busy time count only what came before: they are lower bounds."""
    w = facts.timeline.warps
    full = w["lost"] > 0
    if not full.any():
        return None
    return {
        "full_warps": int(full.sum()),
        "lost_records": int(w["lost"].sum()),
        "covers": "only what each full warp recorded before its segment filled: the window, "
        "counts, times and shares here are lower bounds",
    }


def _rate_rows(facts: _Facts) -> dict:
    """How each warp's cycles became ns: the median rate, and how many warps got their
    rate from each source. Warps of the last two sources have an unreliable time line."""
    w = facts.timeline.warps
    measured = w["rate_from"] <= RATE_OTHERS
    names = ("own_anchors", "sm_fit", "other_warps", "none")
    return {
        "ns_per_cycle": round(float(np.median(w["rate"][measured])), 4) if measured.any() else None,
        "warps_by_source": {n: int((w["rate_from"] == i).sum()) for i, n in enumerate(names)},
        "unreliable_warps": int((w["rate_from"] >= RATE_OTHERS).sum()),
    }


def _group_rows(facts: _Facts) -> list[dict]:
    t = facts.timeline
    table = t.nested
    top = table["parent"] == -1
    waiting_refs = [i for i, ref in enumerate(t.refs) if _region(facts, ref).waiting]
    waiting = np.isin(table["ref"], waiting_refs)
    waits = [s for ref, s in t.spans.items() if "/wait/" in ref]
    # Everything that counts as waiting, as intervals: waiting regions and waits on async
    # operations. They overlap (a wait inside a waiting region, one wait point shared by two
    # operations, waiting regions inside one another): a union per warp counts each ns once.
    spans = [table[waiting][["segment", "start", "end"]]] + [
        w[["segment", "start", "end"]] for w in waits
    ]
    rows = []
    for name in dict.fromkeys(facts.group_of_warp.values()):
        warps = [w for w, g in facts.group_of_warp.items() if g == name]
        mine = np.isin(t.warps["warp"], warps)
        segments, total = t.warps["segment"][mine], facts.warp_time[mine].sum()
        in_group = np.isin(table["segment"], segments)
        length = table["end"] - table["start"]
        covered = length[top & in_group].sum()
        mine_waiting = [x[np.isin(x["segment"], segments)] for x in spans]
        waited = _union_length(np.concatenate(mine_waiting)) if spans else 0.0
        any_wait = any(len(x) for x in mine_waiting)
        rows.append(
            {
                "name": name,
                "warps": _warp_list(warps),
                "ctas": int(len(np.unique(t.warps["cta"][mine]))),
                "covered_pct": _pct(covered, total),
                "waiting_pct": _pct(waited, total) if any_wait else None,
            }
        )
    return rows


def _pct(part: float, whole: float) -> float:
    return round(100 * float(part) / float(whole), 1) if whole else 0.0


def _union_length(spans: np.ndarray) -> float:
    """Total length of the union of intervals, taken per warp (segment)."""
    if not len(spans):
        return 0.0
    order = np.lexsort((spans["start"], spans["segment"]))
    seg, start, end = spans["segment"][order], spans["start"][order], spans["end"][order]
    # Running end of the intervals so far in the same warp: shift each warp past the one before,
    # so that one running maximum serves all of them.
    shift = np.cumsum(np.concatenate([[0], seg[1:] != seg[:-1]])) * (float(end.max()) + 1.0)
    reach = np.maximum.accumulate(end + shift)
    before = np.concatenate([[-np.inf], reach[:-1]])
    return float(np.maximum(0.0, (end + shift) - np.maximum(start + shift, before)).sum())


def _region(facts: _Facts, ref: str):
    return facts.probe.regions[int(ref.rsplit("/", 1)[1])]


def _phase_rows(facts: _Facts) -> list[dict]:
    t, rows = facts.timeline, []
    hardware_by_region = region_hardware(t, facts.hardware) if facts.hardware is not None else {}
    table = t.nested
    length = table["end"] - table["start"]
    inner = np.zeros(len(table))
    has_parent = table["parent"] >= 0
    np.add.at(inner, table["parent"][has_parent], length[has_parent])
    for index, ref in enumerate(t.refs):
        region, span = _region(facts, ref), t.spans[ref]
        mine = table["ref"] == index
        warps = span["segment"] % t.warps_per_cta
        executed_by = np.unique(warps)
        total = _time_of(facts, t.warps["segment"][np.isin(t.warps["warp"], executed_by)])
        durations = length[mine]
        begin, end = (
            _site(facts, ref, kind) for kind in (SiteKind.REGION_BEGIN, SiteKind.REGION_END)
        )
        rows.append(
            {
                "name": region.name,
                "role": region.role,
                "waiting": region.waiting,
                "warps": _warp_list(executed_by),
                "ctas": int(len(np.unique(span["segment"] // t.warps_per_cta))),
                "call_sites": _call_sites(facts, begin),
                "first_line": _echo(begin, SiteKind.REGION_BEGIN, ref),
                "last_line": _echo(end, SiteKind.REGION_END, ref),
                "count": int(len(span)),
                "count_by_warp": {str(int(w)): int((warps == w).sum()) for w in executed_by},
                "total_pct": _pct(durations.sum(), total),
                "self_pct": _pct((durations - inner[mine]).sum(), total),
                "mean_us": round(float(durations.mean()) / 1e3, 3) if len(durations) else None,
                "p50_us": _us(durations, 50),
                "p99_us": _us(durations, 99),
                "unpaired": t.unpaired[ref],
                "flags": [],
            }
        )
        if facts.hardware is not None:  # the whole GPU's curves, weighted by this region
            rows[-1]["hardware"] = hardware_by_region[ref]
    return rows


def _site(facts: _Facts, ref: str, kind: SiteKind):
    return next(
        s for s in facts.plan.sites if any(m.ref == ref and m.kind == kind for m in s.marks)
    )


def _echo(site, kind: SiteKind, ref: str) -> str:
    text = next(m.text for m in site.marks if m.ref == ref and m.kind == kind)
    return f"{site.line}: {text}"


def _call_sites(facts: _Facts, site) -> int:
    """How many call sites the function holding the region has; the kernel's
    entry is launched, which counts as one."""
    for scope in facts.plan.scopes:
        if scope.file == site.file and scope.lines[0] <= site.line <= scope.lines[1]:
            return 1 if scope.is_kernel_entry else scope.called_from
    return 0


def _async_rows(facts: _Facts) -> list[dict]:
    t, rows = facts.timeline, []
    for index, op in enumerate(facts.probe.async_ops):
        ref = f"/async/{index}"
        issue = t.issues.get(ref, np.zeros(0, ISSUE))
        issuers = np.unique(issue["segment"] % t.warps_per_cta)
        consumers: dict[str, list[np.ndarray]] = {}
        for wait_ref, span in t.spans.items():
            if wait_ref.startswith(ref + "/wait/"):
                for warp in np.unique(span["segment"] % t.warps_per_cta):
                    group = facts.group_of_warp[int(warp)]
                    consumers.setdefault(group, []).append(
                        span[span["segment"] % t.warps_per_cta == warp]
                    )
        rows.append(
            {
                "name": op.name,
                "issued_by": ",".join(dict.fromkeys(facts.group_of_warp[int(w)] for w in issuers))
                or None,
                "issued": int(len(issue)),
                "consumers": [
                    _consumer(facts, group, np.concatenate(spans), issue, ref)
                    for group, spans in consumers.items()
                ],
            }
        )
    return rows


def _consumer(facts: _Facts, group: str, waits: np.ndarray, issue: np.ndarray, ref: str) -> dict:
    """Waits of one group on one operation. A wait pairs with the issue of the
    same slot (all slots are 0 when none is given, which is pairing by order)
    in the same CTA: the k-th wait of a warp on slot s with the k-th issue on s."""
    t = facts.timeline
    waits = waits[np.lexsort((waits["start"], waits["segment"]))]
    cta = waits["segment"] // t.warps_per_cta
    issue_cta = issue["segment"] // t.warps_per_cta
    unpaired = int(_beyond_issues(waits, issue, t.warps_per_cta).sum())
    # In flight at a wait: issues in its CTA so far, minus waits before it in this warp.
    so_far = _count_before(issue_cta, issue["time"], cta, waits["start"])
    in_flight = so_far - _rank_within(waits["segment"])
    # It means something only if each waiting warp waits for every issue of its CTA; when
    # warps take turns (pingpong) it would grow without end, so it is left out.
    per_warp = np.bincount(np.unique(waits["segment"], return_inverse=True)[1].ravel())
    issues_of = _counts(issue_cta, np.unique(waits["segment"]) // t.warps_per_cta)
    every = bool(len(waits)) and bool((per_warp >= issues_of).all())
    duration = waits["end"] - waits["start"]
    total = _time_of(facts, np.unique(waits["segment"]))
    return {
        "group": group,
        "waits": int(len(waits)),
        "unpaired": unpaired + _unpaired_waits(t, ref),
        "in_flight": {"mean": round(float(in_flight.mean()), 2), "max": int(in_flight.max())}
        if every
        else None,
        "exposed_wait": {
            "share_of_group_pct": _pct(duration.sum(), total),
            "mean_us": round(float(duration.mean()) / 1e3, 3) if len(duration) else None,
            "p99_us": _us(duration, 99),
        },
    }


def _count_before(major: np.ndarray, time: np.ndarray, at_major: np.ndarray, at: np.ndarray):
    """For each (at_major, at): how many (major, time) have the same major and a time
    not after it. Sorted together, without packing the two into one float."""
    n = len(major)
    kind = np.concatenate([np.zeros(n), np.ones(len(at_major))])  # at equal times, issues first
    order = np.lexsort((kind, np.concatenate([time, at]), np.concatenate([major, at_major])))
    is_issue = order < n
    issues_so_far = np.cumsum(is_issue)
    keys = np.concatenate([major, at_major])[order]
    first = np.concatenate([[True], keys[1:] != keys[:-1]])
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    before_group = np.where(group_start > 0, issues_so_far[group_start - 1], 0)
    counted = np.empty(len(at_major), np.int64)
    counted[order[~is_issue] - n] = (issues_so_far - before_group)[~is_issue]
    return counted


def _unpaired_waits(t: Timeline, ref: str) -> int:
    return sum(n for r, n in t.unpaired.items() if r.startswith(ref + "/wait/"))


def _key(major: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """One integer for a (segment or CTA, slot) pair."""
    return major.astype(np.int64) * (1 << 32) + slot.astype(np.int64)


def _rank_within(keys: np.ndarray) -> np.ndarray:
    """For keys whose equal values come in time order: 0, 1, 2 … within each value."""
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    starts = (
        np.concatenate([[0], np.nonzero(ordered[1:] != ordered[:-1])[0] + 1]) if len(keys) else []
    )
    sizes = np.diff(np.append(starts, len(keys))).astype(np.int64)
    rank = np.empty(len(keys), np.int64)
    rank[order] = np.arange(len(keys)) - np.repeat(np.asarray(starts, np.int64), sizes)
    return rank


def _counts(pool: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """How many values of `pool` equal each value of `keys`."""
    ordered = np.sort(pool)
    return np.searchsorted(ordered, keys, "right") - np.searchsorted(ordered, keys, "left")


def _sm_rows(facts: _Facts) -> dict:
    """Per SM: the share of the kernel's window with a CTA on it, and the most
    CTAs on it at once."""
    w = facts.timeline.warps
    if not len(w):
        return {"busy_pct": None, "ctas_per_sm": None}
    order, starts = np.argsort(w["cta"], kind="stable"), _starts(w["cta"])
    start = np.minimum.reduceat(w["start"][order], starts)  # one CTA: its first warp in,
    end = np.maximum.reduceat(w["end"][order], starts)  # its last warp out
    sm = w["sm"][order][starts]
    window = float(w["end"].max())
    busy, most = [], []
    for one in np.unique(sm):
        s, e = start[sm == one], end[sm == one]
        events = np.concatenate(
            [np.stack([s, np.ones_like(s)], 1), np.stack([e, -np.ones_like(e)], 1)]
        )
        events = events[np.lexsort((events[:, 1], events[:, 0]))]
        level = np.cumsum(events[:, 1])
        busy.append(
            float(np.diff(events[:, 0])[level[:-1] > 0].sum()) / window * 100 if window else 0.0
        )
        most.append(int(level.max()))
    return {
        "busy_pct": {
            "min": round(min(busy), 1),
            "median": round(float(np.median(busy)), 1),
            "max": round(max(busy), 1),
        },
        "ctas_per_sm": {"min": min(most), "max": max(most)},
    }


def _starts(keys: np.ndarray) -> np.ndarray:
    """Where each run of equal keys begins, once sorted."""
    ordered = np.sort(keys, kind="stable")
    return np.concatenate([[0], np.nonzero(ordered[1:] != ordered[:-1])[0] + 1])


METRICS: dict[str, Callable[[_Facts], Any]] = {
    "kernel_window_us": _kernel_window,
    "partial": _partial,
    "rates": _rate_rows,
    "groups": _group_rows,
    "phases": _phase_rows,
    "async": _async_rows,
    "sm": _sm_rows,
}
