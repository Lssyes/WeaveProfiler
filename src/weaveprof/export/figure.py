"""The overview figure (Spec 4.1 item 7).

Responsible for: one static multi-panel picture: hardware curves for the
whole GPU, every SM, the warps of one SM, one CTA enlarged; the software
timeline placed on the hardware time axis.
Not responsible for: choosing which SM and CTA to enlarge (the package).

Without hardware data the figure shows the software timeline only and says
why. A curve is never synthesised.

The plainest picture that answers the questions of Spec 1 for one kernel:
where the time goes (each warp's regions, by colour), who waits for whom
(waiting regions hatched, waits on async operations dark, issues as ticks
on the warp that issues), and whether the hardware agrees (the hardware
panel; empty until hardware data is collected, PR 14). Whether a change
helped is two figures side by side, not one. Its look is decided with the
user once a real kernel has been drawn (Spec 10).

Two steps: `layout` turns the timeline into panels of bars, rows and
ticks (plain arrays, tested without drawing); `write` draws them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from weaveprof.export import Selection, cta_spans
from weaveprof.formats.probe import ProbeSpec
from weaveprof.model import RATE_OTHERS, CaptureData, Timeline

# One rectangle: its row, its time span (µs), what it is (a region's index in
# probe.json, or WAIT for a wait on an async operation) and how deep it is nested.
BAR = np.dtype(
    [("row", "<i8"), ("start", "<f8"), ("end", "<f8"), ("kind", "<i8"), ("level", "<i8")]
)
WAIT = -1
TICK = np.dtype([("row", "<i8"), ("time", "<f8")])  # an issue: on the row of the warp


@dataclass(frozen=True)
class Panel:
    """One panel of the figure: what to draw, not how."""

    title: str
    rows: tuple[str, ...]  # row labels, top to bottom
    bars: np.ndarray  # of BAR
    ticks: np.ndarray  # of TICK
    span: tuple[float, float]  # the time axis, µs


def write(
    timelines: Sequence[Timeline],
    probe: ProbeSpec,
    capture: CaptureData | None,
    shown: Selection,
    path: Path,
    sm_count: int | None = None,
    hardware: np.ndarray | None = None,
    hardware_why: str | None = None,
) -> None:
    """Write overview.png. `sm_count` is the GPU's number of SMs, so that SMs that ran
    no CTA show too; the records only name the SMs that did. `hardware` is the first
    GPU's samples on the records' axis (`decode.align_hardware`): drawn as the top
    panel, on the same time axis as the panels under it, so that what the warps do
    and how busy the GPU is line up vertically. Without it the top says why
    (`hardware_why`)."""
    panels = layout(timelines[0], probe, shown, sm_count)
    _draw(panels, probe, capture, path, notes(timelines[0]), hardware, hardware_why)


WHY_CHARS = 160  # of the reason there are no curves, on the picture


def header(capture: CaptureData | None, notes: list[str], why: str | None = None) -> list[str]:
    """The lines above the panels. Until hardware counters are collected (PR 14), a
    capture is the kernel trace alone: no curves were collected. When they are, the
    field of CaptureData that holds them must be called `hardware` (review 21), or
    this keeps saying they were not collected."""
    hardware = getattr(capture, "hardware", None)
    if why:  # one line on the picture; a long reason (a failed raised run) in feedback.json
        short = why if len(why) <= WHY_CHARS else f"{why[:WHY_CHARS]}... (all of it: feedback.json)"
        first = f"hardware curves: {short}"
    elif hardware is None:
        first = "hardware curves: not collected in this run"
    else:
        first = "hardware curves: collected, not placed on this GPU's records"
    return [first, *(f"note: {n}" for n in notes)]


def notes(timeline: Timeline) -> list[str]:
    """What the reader must know to read the picture right, from the records themselves."""
    w = timeline.warps
    found = []
    full = int((w["lost"] > 0).sum())
    if full:
        found.append(
            f"{full} warps filled their records and lost {int(w['lost'].sum())}: what is drawn "
            "ends where each one filled, so the window and the regions are lower bounds"
        )
    if "rate_from" in (w.dtype.names or ()):
        unsure = int((w["rate_from"] >= RATE_OTHERS).sum())  # and RATE_NONE
        if unsure:
            found.append(
                f"{unsure} warps have no measured ns per cycle: their times are unreliable"
            )
    return found


def layout(
    timeline: Timeline, probe: ProbeSpec, shown: Selection, sm_count: int | None = None
) -> list[Panel]:
    """The three software panels: every SM, the warps of the shown SM, the shown CTA."""
    ctas = cta_spans(timeline)
    window = (0.0, float(ctas["end"].max()) / 1e3 if len(ctas) else 0.0)
    panels = [_every_sm(ctas, window, sm_count)]
    if shown.sms:
        panels.append(_one_sm(timeline, probe, ctas, shown.sms[0], window))
    if shown.ctas:
        panels.append(_one_cta(timeline, probe, ctas, shown.ctas[0]))
    return panels


def _every_sm(ctas: np.ndarray, window: tuple[float, float], sm_count: int | None) -> Panel:
    """One row per SM of the GPU: when a CTA ran on it. An SM that ran none is an empty
    row: a grid smaller than the GPU leaves SMs idle, which is worth seeing. Without the
    GPU's SM count, the rows go up to the highest SM that ran a CTA."""
    ran = np.unique(ctas["sm"])
    top = int(ran.max()) + 1 if len(ran) else 0
    bars = np.zeros(len(ctas), BAR)
    bars["start"], bars["end"] = ctas["start"] / 1e3, ctas["end"] / 1e3
    bars["kind"] = WAIT - 1  # not a region: drawn plain
    if sm_count and top > sm_count:
        # %smid is not promised to be contiguous: numbers past the GPU's count mean gaps, so
        # the idle SMs cannot be placed. One row per SM seen, and the title says so.
        rows = tuple(f"SM {sm}" for sm in ran)
        bars["row"] = np.searchsorted(ran, ctas["sm"])
        of = (
            f"{len(ran)} SMs ran a CTA; their numbers go past the GPU's {sm_count}, so the "
            f"{max(sm_count - len(ran), 0)} idle ones cannot be placed"
        )
    else:
        rows = tuple(f"SM {sm}" for sm in range(max(sm_count or 0, top)))
        bars["row"] = ctas["sm"]
        of = (
            f"{len(ran)} of {sm_count} SMs ran a CTA"
            if sm_count
            else f"{len(ran)} SMs ran a CTA (the SM count of the GPU not given)"
        )
    return Panel(f"{of}: when a CTA ran on each", rows, bars, _no_ticks(), window)


def _one_sm(
    timeline: Timeline, probe: ProbeSpec, ctas: np.ndarray, sm: int, window: tuple[float, float]
) -> Panel:
    """The warps of the CTAs on one SM. CTAs that ran at the same time get rows of
    their own ("the k-th CTA on the SM at once"); one after another share them."""
    on_sm = ctas[ctas["sm"] == sm]
    place = _places(on_sm["start"], on_sm["end"])
    n = timeline.warps_per_cta
    row_of_segment = {
        int(cta) * n + w: int(p) * n + w
        for cta, p in zip(on_sm["cta"], place, strict=True)
        for w in range(n)
    }
    bars, ticks = _executions(timeline, probe, row_of_segment, outermost_only=True)
    places = int(place.max()) + 1 if len(place) else 0
    rows = tuple(
        f"warp {w}" if places == 1 else f"CTA slot {p}, warp {w}"
        for p in range(places)
        for w in range(n)
    )
    title = f"SM {sm}: its {len(on_sm)} CTAs' warps, outermost regions"
    return Panel(title, rows, bars, ticks, window)


def _one_cta(timeline: Timeline, probe: ProbeSpec, ctas: np.ndarray, cta: int) -> Panel:
    """The warps of one CTA, nested regions inside the ones around them."""
    n = timeline.warps_per_cta
    row_of_segment = {cta * n + w: w for w in range(n)}
    bars, ticks = _executions(timeline, probe, row_of_segment, outermost_only=False)
    this = ctas[ctas["cta"] == cta]
    span = (float(this["start"][0]) / 1e3, float(this["end"][0]) / 1e3) if len(this) else (0, 0)
    rows = tuple(f"warp {w}" for w in range(n))
    return Panel(f"CTA {cta}, enlarged: every region, nested inside", rows, bars, ticks, span)


def _executions(
    timeline: Timeline, probe: ProbeSpec, row_of_segment: dict[int, int], outermost_only: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Bars for the region executions and async waits of the chosen warps, and ticks
    for their issues."""
    segments = np.fromiter(row_of_segment, np.int64, len(row_of_segment))
    rows = np.fromiter(row_of_segment.values(), np.int64, len(row_of_segment))
    order = np.argsort(segments)
    segments, rows = segments[order], rows[order]

    def chosen(segment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = np.clip(np.searchsorted(segments, segment), 0, max(len(segments) - 1, 0))
        keep = (segments[at] == segment) if len(segments) else np.zeros(len(segment), bool)
        return keep, rows[at]

    found = []
    nested, depth = timeline.nested, _depth(timeline.nested)
    keep, row = chosen(nested["segment"])
    if outermost_only:
        keep &= nested["parent"] == -1
    bars = np.zeros(int(keep.sum()), BAR)
    bars["row"], bars["level"] = row[keep], depth[keep]
    bars["start"], bars["end"] = nested["start"][keep] / 1e3, nested["end"][keep] / 1e3
    region = np.array([int(r.rsplit("/", 1)[1]) for r in timeline.refs], np.int64)
    bars["kind"] = region[nested["ref"][keep]] if len(region) else []
    found.append(bars)
    for ref, span in timeline.spans.items():
        if "/wait/" in ref:
            keep, row = chosen(span["segment"])
            waits = np.zeros(int(keep.sum()), BAR)
            waits["row"], waits["kind"] = row[keep], WAIT
            waits["start"], waits["end"] = span["start"][keep] / 1e3, span["end"][keep] / 1e3
            found.append(waits)
    ticks = [_no_ticks()]
    for issue in timeline.issues.values():
        keep, row = chosen(issue["segment"])
        tick = np.zeros(int(keep.sum()), TICK)
        tick["row"], tick["time"] = row[keep], issue["time"][keep] / 1e3
        ticks.append(tick)
    return np.concatenate(found), np.concatenate(ticks)


def _depth(nested: np.ndarray) -> np.ndarray:
    """How many executions each one is inside of: 0 for an outermost one."""
    depth = np.zeros(len(nested), np.int64)
    parent = nested["parent"].copy()
    while (inside := parent >= 0).any():
        depth[inside] += 1
        parent[inside] = nested["parent"][parent[inside]]
    return depth


def _places(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """For intervals on one SM: the lowest row free when each starts, so that
    intervals at the same time never share a row."""
    place = np.zeros(len(start), np.int64)
    free_at: list[float] = []  # per row: when its last interval ends
    for i in np.argsort(start, kind="stable"):
        row = next((r for r, t in enumerate(free_at) if t <= start[i]), len(free_at))
        if row == len(free_at):
            free_at.append(0.0)
        free_at[row], place[i] = end[i], row
    return place


def _no_ticks() -> np.ndarray:
    return np.zeros(0, TICK)


def _draw(
    panels: list[Panel],
    probe: ProbeSpec,
    capture: CaptureData | None,
    path: Path,
    notes: Sequence[str] = (),
    hardware: np.ndarray | None = None,
    hardware_why: str | None = None,
) -> None:
    """Draw the panels under a hardware panel. Imported here: only drawing needs it."""
    from matplotlib.figure import Figure  # only drawing needs it
    from matplotlib.patches import Patch

    top = 2.2 + 0.2 * len(notes) if hardware is not None else 0.5 + 0.2 * len(notes)
    heights = [top] + [max(1.5, min(6.0, 0.18 * len(p.rows))) for p in panels]
    figure = Figure(figsize=(14, sum(heights) + 1.2), layout="constrained")
    axes = figure.subplots(len(heights), 1, height_ratios=heights, squeeze=False)[:, 0]
    if hardware is not None:
        _draw_curves(axes[0], hardware, panels[0].span, list(notes))
    else:
        axes[0].axis("off")
        lines = header(capture, list(notes), hardware_why)
        axes[0].text(0.0, 0.5, "\n".join(lines), va="center", fontsize=9)
    colours = _colours(len(probe.regions))
    for ax, panel in zip(axes[1:], panels, strict=True):
        _draw_panel(ax, panel, probe, colours)
    handles = [
        Patch(facecolor=colours[i], hatch="//" if r.waiting else None, label=_label(r))
        for i, r in enumerate(probe.regions)
    ]
    handles.append(Patch(facecolor="0.25", label="waiting on an async operation"))
    handles.append(Patch(facecolor="white", edgecolor="black", label="| issue"))
    figure.legend(handles=handles, loc="outside upper center", ncols=min(len(handles), 5))
    figure.savefig(path, dpi=100)


def _draw_curves(ax, samples: np.ndarray, span: tuple[float, float], notes: list[str]) -> None:
    """The whole GPU's curves, in percent, on the panels' time axis (µs)."""
    for name in samples.dtype.names:
        if name == "time" or np.isnan(samples[name]).all():
            continue
        ax.plot(samples["time"] / 1e3, samples[name], linewidth=0.8, label=name)
    ax.set_xlim(*span)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of the GPU", fontsize=8)
    ax.legend(loc="upper right", fontsize=7, ncols=5)
    title = "hardware curves (whole GPU), on the records' time axis"
    ax.set_title("\n".join([title, *(f"note: {n}" for n in notes)]), loc="left", fontsize=9)


def _colours(n: int) -> list:
    """A colour for each region, all different up to 38: tab20 with its strong half first
    (clearly different hues), then its light half, then tab20b; without tab20's two greys,
    which are the CTAs on an SM and the waits on async operations."""
    from matplotlib import colormaps

    tab20 = [c for c in colormaps["tab20"].colors if not (c[0] == c[1] == c[2])]
    pool = [*tab20[0::2], *tab20[1::2], *colormaps["tab20b"].colors]
    return [pool[i % len(pool)] for i in range(n)]


def _draw_panel(ax, panel: Panel, probe: ProbeSpec, colours: list) -> None:
    """Regions as bars (nested ones thinner, on top), waits as thin dark bars on top of
    those, issues as ticks."""
    bars = panel.bars
    for level in np.unique(bars["level"]):
        for kind in np.unique(bars["kind"][(bars["level"] == level) & (bars["kind"] >= 0)]):
            these = bars[(bars["level"] == level) & (bars["kind"] == kind)]
            hatch = "//" if probe.regions[kind].waiting else None
            _bars_on_rows(ax, these, max(0.25, 0.8 - 0.2 * level), colours[kind], hatch)
    _bars_on_rows(ax, bars[bars["kind"] < WAIT], 0.8, "0.6", None)  # CTAs on an SM
    _bars_on_rows(ax, bars[bars["kind"] == WAIT], 0.3, "0.25", None)
    if len(panel.ticks):
        # In a strip along the top of the row: thousands of issues must not hide the bars.
        rows = panel.ticks["row"]
        ax.vlines(panel.ticks["time"], rows - 0.5, rows - 0.3, colors="black", linewidth=0.5)
    ax.set_ylim(len(panel.rows) - 0.5, -0.5)
    step = max(1, len(panel.rows) // 24)
    ax.set_yticks(range(0, len(panel.rows), step), panel.rows[::step], fontsize=7)
    ax.set_xlim(*panel.span)
    ax.set_xlabel("µs from the first warp's start")
    ax.set_title(panel.title, loc="left", fontsize=9)


def _bars_on_rows(ax, bars: np.ndarray, height: float, colour: str, hatch: str | None) -> None:
    for row in np.unique(bars["row"]):
        these = bars[bars["row"] == row]
        ax.broken_barh(
            list(zip(these["start"], these["end"] - these["start"], strict=True)),
            (row - height / 2, height),
            facecolors=colour,
            hatch=hatch,
            linewidth=0,
        )


def _label(region) -> str:
    extra = [region.role] if region.role else []
    extra += ["waiting"] if region.waiting else []
    return region.name + (f" ({', '.join(extra)})" if extra else "")
