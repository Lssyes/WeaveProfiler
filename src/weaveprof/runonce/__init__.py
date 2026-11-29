"""The helper the agent's run_once.py calls: `wp.run(call, outputs=...)` (UI 1.1).

Responsible for: what happens inside the tested process: calling `call` the
planned number of times with device synchronisation and timing around each,
creating the record buffer, bracketing one call with collector markers,
saving outputs and records.
Not responsible for: starting the process, `wrap`, or the collector (runner
and capture do that from outside).

The work is done by a small C library so that a C++ program can call the
same code later; this module is the thin Python layer over it. It imports
nothing but the standard library: it runs inside the user's environment.

Not implemented yet: arrives in rw/05-runonce.
"""

from collections.abc import Callable, Mapping
from typing import Any


def run(call: Callable[[], None], outputs: Mapping[str, Any]) -> None:
    """Run `call` as the engine planned for this run.

    `call` launches the tested kernel and nothing else: no synchronisation,
    no timing, no GPU selection of its own, and the same result every time
    (UI 1.2). `outputs` maps a name to each device array `call` writes.
    """
    raise NotImplementedError("runonce.run arrives in rw/05-runonce")
