"""The checks on the compiled kernel: structure and occupancy (Spec 4.4), and which
compiled instance is the profiled one (UI 2.4 item 9)."""

from collections.abc import Sequence
from math import ceil
from typing import Any

from weaveprof.checks._common import Evidence, _blocking, _Found, _problem
from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.records import TAG_END
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import InjectionPlan
from weaveprof.model import Instance
from weaveprof.platforms.base import Platform


def compiled_kernel(
    original: Sequence[Instance],
    instrumented: Sequence[Instance],
    plan: InjectionPlan,
    platform: Platform,
) -> tuple[Instance, Instance]:
    """The instrumented build's instance that holds this plan's probes, and the
    original build's instance of the same name, for the best architecture the
    device runs.

    Found by the probes' tags, not by the kernel's name: with `entry`, every
    instance of a library's kernel has that name and only the ones that run the
    probed function hold probes. The same code under the same name in several
    files (an object and the program it is linked into) is one instance. Not
    exactly one: rejected with the candidates, never guessed.
    """
    tags = {site.id | (0 if site.before else TAG_END) for site in plan.sites}
    ranked = [(_rank(i, platform), i) for i in instrumented if i.probes & tags]
    best = min((rank for rank, _ in ranked if rank is not None), default=None)
    probed = _distinct(i for rank, i in ranked if rank == best)
    if len(probed) != 1:
        raise Rejected([_ambiguous(probed, "instrumented")], _NEXT)
    (chosen,) = probed
    same = _distinct(i for i in original if (i.name, i.arch) == (chosen.name, chosen.arch))
    if len(same) != 1:
        raise Rejected([_ambiguous(same, "original", chosen.name)], _NEXT)
    return same[0], chosen


_NEXT = (
    "Tell the user which compiled kernels the probes ended up in; "
    "the tool measures one kernel and does not choose among several."
)


def _rank(instance: Instance, platform: Platform) -> int | None:
    """Its place in the device's architectures; code for none of them never runs."""
    if instance.arch is None:  # the file does not say: it holds code for one architecture
        return len(platform.archs)
    return platform.archs.index(instance.arch) if instance.arch in platform.archs else None


def _distinct(instances) -> list[Instance]:
    seen: dict[Any, Instance] = {}
    for i in instances:
        key = (i.name, i.arch, i.registers, i.shared, tuple(sorted(i.instructions.items())))
        seen.setdefault((key, i.probes), i)
    return list(seen.values())


def _ambiguous(found: list[Instance], build: str, name: str | None = None) -> Problem:
    if build == "instrumented":
        what = f"{len(found)} compiled kernels hold this run's probes, not exactly one"
    else:
        what = f"the original build has {len(found)} compiled kernels named like the probed one"
    return _problem(
        Check.INPUT,
        what,
        Action.NONE,
        "agent",
        measured={
            "build": build,
            "name": name,
            "candidates": [{"name": i.name, "arch": i.arch, "file": str(i.file)} for i in found],
        },
        where="probe.json:/kernel",
    )


@_blocking
def structure(evidence: Evidence) -> _Found:
    """The main instructions are equal in number before and after."""
    original, instrumented = evidence.kernel
    counts = {
        name: (original.instructions.get(name, 0), instrumented.instructions.get(name, 0))
        for name in evidence.platform.main_instructions
    }
    summary = {
        "main_instructions": {
            "orig": sum(o for o, _ in counts.values()),
            "inst": sum(i for _, i in counts.values()),
        },
        "by_instruction": {n: {"orig": o, "inst": i} for n, (o, i) in counts.items() if o or i},
        "kernel": instrumented.name,
    }
    problems = [
        _problem(
            Check.STRUCTURE,
            f"the instrumented kernel has {i} {name} instructions, the original {o}",
            Action.NONE,
            "user",
            measured={"instruction": name, "orig": o, "inst": i},
        )
        for name, (o, i) in counts.items()
        if o != i
    ]
    then = (
        "Tell the user which main instructions the probes changed: the instrumented "
        "kernel is not the same computation, and moving probes is the user's call."
    )
    return summary, problems, then


@_blocking
def occupancy(evidence: Evidence) -> _Found:
    """Each compute unit still fits as many CTAs as before.

    Shared memory the launch adds (dynamic) is the same for both builds but is
    not in the compiled file; it comes from the collector's trace. Without it,
    the counts in the summary leave it out (they are the most that could fit),
    and the check fails when some size of it would fit fewer CTAs: more
    registers do exactly when the counts without it already differ (more
    shared memory of the launch only lowers the shared-memory limit, the same
    for both builds); more static shared memory may for some size, so it fails.
    """
    original, instrumented = evidence.kernel
    block = next((t.block for t in evidence.records.values() if all(t.block)), None)
    dynamic = evidence.dynamic_shared
    if block is None:
        problem = _problem(
            Check.OCCUPANCY,
            "how many CTAs fit cannot be worked out: the records give no block size",
            Action.NONE,
            "user",
        )
        return {"ctas_per_sm": None}, [problem], _OCCUPANCY_NEXT
    threads = block[0] * block[1] * block[2]
    fits = [
        _fits(evidence.platform, threads, k.registers, k.shared + (dynamic or 0))
        for k in (original, instrumented)
    ]
    before, after = (min(f.values()) for f in fits)
    used = {w: (getattr(original, w), getattr(instrumented, w)) for w in ("registers", "shared")}
    summary = {
        "ctas_per_sm": {"orig": before, "inst": after},
        **{w: {"orig": o, "inst": i} for w, (o, i) in used.items()},
        "dynamic_shared": dynamic,
    }
    if dynamic is not None:  # the counts are exact: fewer is fewer, and it is what grew
        grew = [(w, o, i) for w, (o, i) in used.items() if i > o] if after < before else []
    else:  # fewer for some size of the launch's shared memory: see the docstring
        grew = [
            (w, o, i) for w, (o, i) in used.items() if i > o and (w == "shared" or after < before)
        ]
    problems = [
        _problem(
            Check.OCCUPANCY,
            f"the instrumented kernel uses more {what} ({o} before, {i} after)"
            + (
                f": {after} CTAs fit on a compute unit, {before} before"
                if dynamic is not None
                else ", which fits fewer CTAs for some sizes of the launch's shared memory; "
                "without the collector's trace the tool does not know that size"
            ),
            Action.NONE,
            "user",
            measured={
                "resource": what,
                "orig": o,
                "inst": i,
                "ctas_per_sm": summary["ctas_per_sm"],
            },
        )
        for what, o, i in grew
    ]
    return summary, problems, _OCCUPANCY_NEXT


_OCCUPANCY_NEXT = (
    "Tell the user that the probes changed how many CTAs fit on a compute unit, "
    "and by which resource; the measurement would not be of the same kernel."
)


def _fits(platform: Platform, threads: int, registers: int, shared: int) -> dict[str, int]:
    """How many CTAs fit on one compute unit, by each limit."""
    unit, warp = platform.unit, platform.warp_size
    warps = ceil(threads / warp)
    per_warp = ceil(registers * warp / unit.register_unit) * unit.register_unit
    per_cta = ceil((shared + unit.shared_reserved) / unit.shared_unit) * unit.shared_unit
    return {
        "threads": unit.threads // (warps * warp),
        "ctas": unit.ctas,
        "registers": (unit.registers // per_warp) // warps if per_warp else unit.ctas,
        "shared": unit.shared // per_cta,
    }
