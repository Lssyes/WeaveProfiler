"""Whether the profiled kernel's launches fit the traced range (review 18; UI 1.8 item 1).

Not a check of its own: its problems go with the overhead check, whose kernel times
come from these launches, and with the input when `launch` is missing or too large.
"""

from collections.abc import Mapping

from weaveprof.checks._common import _problem
from weaveprof.formats.feedback import Problem
from weaveprof.formats.vocab import Action, Check


def launches_per_call(
    counts: Mapping[int, int], calls: int, launch: int | None
) -> tuple[int | None, list[Problem]]:
    """How many times each traced call launched the profiled kernel, from each
    process's count over `calls` traced calls, and the problems.

    Every process must have launched it the same whole number of times per call, at
    least once: anything else is said, never guessed around (a range edge that cut a
    launch off, or a process that did other work). More than one a call needs
    probe.json's `launch`, below that number (UI 1.8 item 1).
    """
    problems = []
    per_call = {}
    for pid, count in sorted(counts.items()):
        if count == 0 or count % calls:
            problems.append(
                _problem(
                    Check.OVERHEAD,
                    f"process {pid} launched the profiled kernel {count} times in "
                    f"{calls} traced calls: not the same number in each call",
                    Action.NONE,
                    "user",
                    measured={"pid": pid, "launches": count, "calls": calls},
                )
            )
        else:
            per_call[pid] = count // calls
    if len(set(per_call.values())) > 1:
        problems.append(
            _problem(
                Check.OVERHEAD,
                "the processes launched the profiled kernel a different number of times a call",
                Action.NONE,
                "user",
                measured={"per_call": {str(p): n for p, n in per_call.items()}},
            )
        )
    if problems or not per_call:
        return None, problems
    (n,) = set(per_call.values())
    if n > 1 and launch is None:
        problems.append(
            _problem(
                Check.INPUT,
                f"`call` launches the profiled kernel {n} times; probe.json does not say "
                "which one to profile",
                Action.FIX_INPUT,
                "agent",
                measured={"launches_per_call": n},
                where="probe.json:/launch",
            )
        )
    elif launch is not None and launch >= n:
        problems.append(
            _problem(
                Check.INPUT,
                f"probe.json asks for launch {launch}, but `call` launches the profiled "
                f"kernel {n} times (counted from 0)",
                Action.FIX_INPUT,
                "agent",
                measured={"launches_per_call": n, "launch": launch},
                where="probe.json:/launch",
            )
        )
    return n, problems
