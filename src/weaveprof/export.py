"""Capability: write the Perfetto trace (Spec 4.1 item 8, UI 4.5).

Responsible for: one track per warp, grouped by SM and GPU; counter tracks
for hardware curves; keeping the file within a slice budget by exporting
only some SMs in per-warp detail, and saying which.
Not responsible for: the static figure (render); reading records (decode).

Not implemented yet: arrives after the first end-to-end run.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from weaveprof.formats.summary import TraceCover
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import CaptureData, Timeline


@dataclass(frozen=True)
class TraceSelection:
    """What to export in per-warp detail. None means: let the budget decide."""

    sms: tuple[int, ...] | None
    ctas: tuple[int, ...] | None


def write_trace(
    timelines: Sequence[Timeline],
    capture: CaptureData | None,
    plan: InjectionPlan,
    selection: TraceSelection,
    path: Path,
) -> TraceCover:
    """Write the trace file and report how much of the records it covers."""
    raise NotImplementedError("export.write_trace arrives after the first end-to-end run")
