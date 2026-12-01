"""summary.json: the numbers of one profile call (UI 4.2).

Responsible for: the shape of summary.json. Facts only, no conclusions.
Not responsible for: computing any of the numbers.

summary.json is written only when a call got as far as decoding records. A
call that stops earlier (bad input, a build that fails) leaves feedback.json
only.

Each part of the file is given its shape by the change that first computes it.
"""

from typing import Literal

from pydantic import Field

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import ExitCode


class Summary(Strict):
    """The whole of summary.json."""

    schema_: Literal[1] = Field(default=1, alias="schema")
    code: ExitCode
