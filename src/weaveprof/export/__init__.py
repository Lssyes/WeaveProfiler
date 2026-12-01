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

Not implemented yet.
"""

from collections.abc import Sequence
from dataclasses import dataclass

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
    raise NotImplementedError("export.select is not implemented yet")
