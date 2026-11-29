"""Capability: turn raw records into a timeline and its numbers (Spec 4.1 item 5).

Responsible for: pairing the begin and end of each phase; pairing each wait
of an async operation with its issue, within a warp and across warps;
grouping warps by the phases they actually executed; the software metrics
of the summary.
Not responsible for: judging the result (checks) or drawing it (render).

Everything is array arithmetic: one kernel can write more than ten million
records. Metrics live in one table, name to function; adding a metric is
adding a function (Spec 9).

Not implemented yet: arrives in rw/07-decode.
"""

from pathlib import Path

from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.summary import GpuSummary
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import CaptureData, Timeline


def read_timeline(records: Path, plan: InjectionPlan) -> Timeline:
    """Decode one GPU's records. Unpaired or out-of-order records become problems."""
    raise NotImplementedError("decode.read_timeline arrives in rw/07-decode")


def summarize(
    timeline: Timeline, plan: InjectionPlan, probe: ProbeSpec, capture: CaptureData | None
) -> GpuSummary:
    """The per-GPU block of summary.json (UI 4.2)."""
    raise NotImplementedError("decode.summarize arrives in rw/07-decode")
