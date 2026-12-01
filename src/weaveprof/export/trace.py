"""The Perfetto trace (Spec 4.1 item 8, UI 4.5).

Responsible for: one track per warp, grouped by SM and GPU; counter tracks
for hardware curves; per-warp detail only for the SMs and CTAs selected.
Not responsible for: choosing them (the package).

Not implemented yet.
"""

from collections.abc import Sequence
from pathlib import Path

from weaveprof.export import Selection
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import CaptureData, Timeline


def write(
    timelines: Sequence[Timeline],
    capture: CaptureData | None,
    plan: InjectionPlan,
    shown: Selection,
    path: Path,
) -> None:
    """Write the trace file."""
    raise NotImplementedError("export.trace.write is not implemented yet")
