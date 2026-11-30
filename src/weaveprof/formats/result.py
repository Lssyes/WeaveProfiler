"""The result of one profile call (UI 3.2).

Responsible for: the shape of the result that an MCP call returns and that
the command line prints as the last line of standard output.
Not responsible for: producing it (pipeline).
"""

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import Check, ExitCode, Who


class ProfileResult(Strict):
    """Short on purpose: the caller's channel may truncate output."""

    code: ExitCode
    who: Who | None  # whose move it is; None when the call passed
    host: str  # with `out`: which machine and directory hold the artifacts
    out: str | None  # None when the call failed before the directory existed
    failed: tuple[Check, ...]  # blocking checks that did not pass
    flagged: int  # regions marked but not blocked (Spec 4.4)
    read: str | None  # the file to read next
    files: dict[str, int]  # every file produced by this call, in bytes
    error: str | None = None  # the engine's own error message, when `code` is 3

    def line(self) -> str:
        """The single-line JSON form."""
        return self.model_dump_json()
