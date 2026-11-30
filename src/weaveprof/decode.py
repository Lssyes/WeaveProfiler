"""Capability: turn raw records into a timeline and its numbers (Spec 4.1 item 5).

Responsible for: pairing the begin and end of each region; pairing each wait
of an async operation with its issue, within a warp and across warps;
grouping warps by the regions they actually executed; the software metrics
of the summary.
Not responsible for: judging the result (checks) or showing it (export).

Everything is array arithmetic: one kernel can write more than ten million
records. Metrics live in one table, name to function; adding a metric is
adding a function (Spec 9).

Not implemented yet.
"""

from pathlib import Path
from typing import Any

from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import CaptureData, Timeline


def read_timeline(records: Path, plan: InjectionPlan) -> Timeline:
    """Decode one GPU's records. Unpaired or out-of-order records become problems."""
    raise NotImplementedError("decode.read_timeline is not implemented yet")


def summarize(
    timeline: Timeline, plan: InjectionPlan, probe: ProbeSpec, capture: CaptureData | None
) -> dict[str, Any]:
    """What summary.json says about one GPU (UI 4.2)."""
    raise NotImplementedError("decode.summarize is not implemented yet")
