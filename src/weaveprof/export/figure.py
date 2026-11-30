"""The overview figure (Spec 4.1 item 7).

Responsible for: one static multi-panel picture: hardware curves for the
whole GPU, every SM, the warps of one SM, one CTA enlarged; the software
timeline placed on the hardware time axis.
Not responsible for: choosing which SM and CTA to enlarge (the package).

Without hardware data the figure shows the software timeline only and says
why. A curve is never synthesised.

Not implemented yet.
"""

from collections.abc import Sequence
from pathlib import Path

from weaveprof.export import Selection
from weaveprof.model import CaptureData, Timeline


def write(
    timelines: Sequence[Timeline], capture: CaptureData | None, shown: Selection, path: Path
) -> None:
    """Write overview.png."""
    raise NotImplementedError("export.figure.write is not implemented yet")
