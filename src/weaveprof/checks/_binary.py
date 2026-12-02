"""The checks on the compiled kernel: structure and occupancy (Spec 4.4), and which
compiled instance is the profiled one (UI 2.4 item 9)."""

from collections.abc import Sequence
from math import ceil
from typing import Any

from weaveprof.checks._common import Evidence, _blocking, _Found, _problem
from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.records import TAG_END, TAG_OPEN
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
    probed function hold probes. And not every instance holding probes: another
    kernel may call an instrumented function too. The profiled one runs the entry
    function, so it also holds the entry anchor (the recorder's scope object
    writes it) or a probe in the entry function. The same code under the same
    name in several files (an object and the program it is linked into) is one
    instance. Not exactly one: rejected with the candidates, never guessed.
    """
    tags = {_tag(site) for site in plan.sites}
    entry = [s for s in plan.scopes if s.is_kernel_entry]
    in_entry = {
        _tag(site)
        for site in plan.sites
        for e in entry
        if site.file == e.file and e.lines[0] <= site.line <= e.lines[1]
    }
    holding = [i for i in instrumented if i.probes & tags]
    runs_entry = [i for i in holding if TAG_OPEN in i.probes or i.probes & in_entry]
    ranked = [(_rank(i, platform), i) for i in runs_entry]
    best = min((rank for rank, _ in ranked if rank is not None), default=None)
    probed = _distinct(i for rank, i in ranked if rank == best)
    if len(probed) != 1:
        others = _distinct(i for i in holding if i not in runs_entry)
        raise Rejected([_ambiguous(probed, "instrumented", others=others)], _NEXT)
    (chosen,) = probed
    same = _distinct(i for i in original if (i.name, i.arch) == (chosen.name, chosen.arch))
    if len(same) != 1:
        raise Rejected([_ambiguous(same, "original", chosen.name)], _NEXT)
    return same[0], chosen


_NEXT = (
    "Tell the user which compiled kernels the probes ended up in; "
    "the tool measures one kernel and does not choose among several."
)


def _tag(site) -> int:
    return site.id | (0 if site.before else TAG_END)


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


def _ambiguous(
    found: list[Instance], build: str, name: str | None = None, others: Sequence[Instance] = ()
) -> Problem:
    measured: dict[str, Any] = {}
    if build == "instrumented":
        what = (
            f"{len(found)} compiled kernels hold this run's probes and run the entry "
            "function, not exactly one"
        )
        # They call an instrumented function but hold neither the entry anchor nor a
        # probe of the entry function: other kernels, never the profiled one.
        measured["not_running_the_entry"] = [_named(i) for i in others]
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
            "candidates": [_named(i) for i in found],
        }
        | measured,
        where="probe.json:/kernel",
    )


def _named(i: Instance) -> dict[str, Any]:
    return {"name": i.name, "arch": i.arch, "file": str(i.file)}


@_blocking
def structure(evidence: Evidence) -> _Found:
    """The main instructions are equal in number before and after. Also shown,
    never checked: the synchronization instructions before and after, and the
    plan's probes the instrumented kernel does not hold (compiled away)."""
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
        "sync_instructions": {
            n: {
                "orig": original.instructions.get(n, 0),
                "inst": instrumented.instructions.get(n, 0),
            }
            for n in evidence.platform.sync_instructions
        },
        "missing_probes": [
            {"id": s.id, "file": s.file, "line": s.line, "before": s.before}
            for s in evidence.plan.sites
            if _tag(s) not in instrumented.probes
        ],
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

    The block size and the shared memory the launch adds (dynamic, the same for
    both builds and not in the compiled file) are the recorded launch's: the
    recorder writes them on the device (review 19), so no collector is needed.
    """
    original, instrumented = evidence.kernel
    launch = next((t for t in evidence.records.values() if all(t.block)), None)
    if launch is None or launch.dynamic_shared is None:
        problem = _problem(
            Check.OCCUPANCY,
            "how many CTAs fit cannot be worked out: the records give no block size",
            Action.NONE,
            "user",
        )
        return {"ctas_per_sm": None}, [problem], _OCCUPANCY_NEXT
    block, dynamic = launch.block, launch.dynamic_shared
    threads = block[0] * block[1] * block[2]
    fits = [
        _fits(evidence.platform, threads, k.registers, k.shared + dynamic)
        for k in (original, instrumented)
    ]
    before, after = (min(f.values()) for f in fits)
    used = {w: (getattr(original, w), getattr(instrumented, w)) for w in ("registers", "shared")}
    summary = {
        "ctas_per_sm": {"orig": before, "inst": after},
        **{w: {"orig": o, "inst": i} for w, (o, i) in used.items()},
        "dynamic_shared": dynamic,
    }
    # The counts are exact: fewer is fewer, and it is what grew.
    grew = [(w, o, i) for w, (o, i) in used.items() if i > o] if after < before else []
    problems = [
        _problem(
            Check.OCCUPANCY,
            f"the instrumented kernel uses more {what} ({o} before, {i} after): "
            f"{after} CTAs fit on a compute unit, {before} before",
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
