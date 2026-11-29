"""Capability: seal a passing artifact directory and verify a seal (Spec 6, UI 4.4).

Responsible for: writing seal.json for a call that passed, binding the
artifacts to the inputs, the source hashes and how the call was made
(hardware mode, tolerance); checking later that nothing changed.
Not responsible for: where the key lives (install decides), or keeping
anyone away from it (hooks).

Not implemented yet: arrives after the first end-to-end run.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    reason: str  # what does not match, when not ok


def seal(out_dir: Path, source_dir: Path) -> None:
    """Write seal.json into an artifact directory whose checks all passed.

    How the call was made is read from the summary and the input copy in
    `out_dir`; it is not passed in a second time.
    """
    raise NotImplementedError("seal.seal arrives after the first end-to-end run")


def verify(out_dir: Path) -> VerifyResult:
    """Check that the artifacts still match their seal."""
    raise NotImplementedError("seal.verify arrives after the first end-to-end run")
