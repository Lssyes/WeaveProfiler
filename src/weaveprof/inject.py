"""Capability: turn probe.json into an instrumented copy (Spec 4.1 item 1).

Responsible for: asking `frontends.for_sources` which frontend reads the
declared sources, getting the injection plan from it, having it write the
instrumented files into a copy, and producing the diff a human can read.
Not responsible for: understanding any language (frontends); what a probe
does when it runs (recorders); the user's source directory, which is only
ever read.

The same input always gives the same instrumented text.

Not implemented yet: `plan` arrives in rw/03-inject-scope, `write` and `diff`
in rw/05-inject-write.
"""

from pathlib import Path

from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, RecorderConstants


def plan(probe: ProbeSpec, source_dir: Path) -> InjectionPlan:
    """Check every location of probe.json against the source and place the probes.

    Raises Rejected when a location is not legal (UI 2.4); each problem
    names the nearest legal location.
    """
    raise NotImplementedError("inject.plan arrives in rw/03-inject-scope")


def write(plan: InjectionPlan, copy_dir: Path, constants: RecorderConstants) -> None:
    """Write the instrumented files into `copy_dir`, replacing earlier ones.

    Called once for the counting build and again, with the measured
    constants, for the final build (UI 1.5).
    """
    raise NotImplementedError("inject.write arrives in rw/05-inject-write")


def diff(source_dir: Path, copy_dir: Path, plan: InjectionPlan) -> str:
    """Unified diff of every instrumented file against its original (injected.diff)."""
    raise NotImplementedError("inject.diff arrives in rw/05-inject-write")
