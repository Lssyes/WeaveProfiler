"""Orchestration: report the facts about this machine (Spec 4.3, UI 3.4).

Responsible for: finding out and reporting: the GPUs and whether other
processes are on them, the compiler, whether the collector exists and
whether it can sample without elevation, whether passwordless elevation is
possible, whether the engine's dependencies are complete, where the MCP
server and the hooks are registered and whether the hooks are in effect,
and how much disk the default run directory uses.
Not responsible for: preparing the environment, asking anyone, or
remembering what anyone agreed to (Spec 5.3). It has no function that
writes configuration.

Not implemented yet: arrives after the first end-to-end run. The shape of
the report is fixed then.
"""

from typing import Any


def doctor() -> dict[str, Any]:
    """Collect the facts listed above. Facts only: no advice, no decisions."""
    raise NotImplementedError("doctor.doctor arrives after the first end-to-end run")
