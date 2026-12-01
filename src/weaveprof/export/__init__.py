"""Capability: turn the decoded timeline into files a person looks at.

Responsible for: the overview figure and the Perfetto trace, one module per
format; and the one choice both share: which SMs and CTAs are shown in
detail. Sharing it guarantees that the SM enlarged in the figure is in the
trace too.
Not responsible for: any number in the summary (decode); reading records
(decode).

Adding an output format is adding a module here.

    figure  overview.png: one static picture, to get the gist (Spec 4.1 item 7)
    trace   the Perfetto file, to look closely (Spec 4.1 item 8, UI 4.5)

What is shown in detail (UI 4.2, "what the figure shows"): the SM whose
busy time is the median of all SMs, and on it the CTA whose duration is the
median of the CTAs that ran there. For now on the first GPU only: how
several GPUs are shown is decided with the merged timeline (after the
pause in Spec 10).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from weaveprof.model import Timeline


@dataclass(frozen=True)
class Selection:
    """Which SMs and CTAs are shown in detail. None: the engine chooses."""

    sms: tuple[int, ...] | None
    ctas: tuple[int, ...] | None


def select(timelines: Sequence[Timeline], asked: Selection) -> Selection:
    """Settle what is shown in detail: what was asked for, otherwise what fits.

    Not everything fits: one kernel can write more than ten million records.
    """
    ctas = cta_spans(timelines[0]) if timelines else np.zeros(0, CTA)
    if not len(ctas):
        return asked
    sms = np.unique(ctas["sm"])
    busy = [_union(ctas[ctas["sm"] == sm]) for sm in sms]
    sm = asked.sms[0] if asked.sms else int(sms[np.argsort(busy, kind="stable")[len(sms) // 2]])
    if asked.ctas:
        return Selection((sm,), asked.ctas)
    on_sm = ctas[ctas["sm"] == sm]
    duration = on_sm["end"] - on_sm["start"]
    cta = int(on_sm["cta"][np.argsort(duration, kind="stable")[len(on_sm) // 2]])
    return Selection((sm,), (cta,))


# One row per CTA that started: its number, its SM, its first warp in, its last warp out (ns).
CTA = np.dtype([("cta", "<i8"), ("sm", "<i8"), ("start", "<f8"), ("end", "<f8")])


def cta_spans(timeline: Timeline) -> np.ndarray:
    """Each CTA of the timeline, from its warps."""
    w = timeline.warps
    ctas, first = np.unique(w["cta"], return_index=True)
    at = np.searchsorted(ctas, w["cta"])
    out = np.zeros(len(ctas), CTA)
    out["cta"], out["sm"] = ctas, w["sm"][first]
    out["start"], out["end"] = np.inf, -np.inf
    np.minimum.at(out["start"], at, w["start"])
    np.maximum.at(out["end"], at, w["end"])
    return out


def _union(spans: np.ndarray) -> float:
    """Time covered by at least one of these intervals."""
    order = np.argsort(spans["start"])
    start, end = spans["start"][order], spans["end"][order]
    reach = np.maximum.accumulate(end)
    before = np.concatenate([[-np.inf], reach[:-1]])
    return float(np.maximum(0.0, end - np.maximum(start, before)).sum())
