"""Capability: draw overview.png (Spec 4.1 item 7, UI 4.2 "what the figure shows").

Responsible for: one static multi-panel figure: hardware curves for the whole
GPU, every SM, the warps of one SM, one CTA enlarged; the software timeline
placed on the hardware time axis.
Not responsible for: choosing what goes into the Perfetto file (export), or
any number in the summary (decode).

Without hardware data the figure shows the software timeline only and says
why. A curve is never synthesised.

Not implemented yet: arrives in rw/13-render.
"""

from collections.abc import Sequence
from pathlib import Path

from weaveprof.formats.summary import Summary
from weaveprof.model import CaptureData, Timeline


def overview(
    timelines: Sequence[Timeline], capture: CaptureData | None, summary: Summary, path: Path
) -> None:
    """Write the figure. Which SM and CTA to enlarge is read from the summary."""
    raise NotImplementedError("render.overview arrives in rw/13-render")
