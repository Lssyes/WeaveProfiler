"""The output check (UI 1.6)."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weaveprof.checks._common import (
    Evidence,
    Process,
    _absent,
    _blocking,
    _Found,
    _problem,
)
from weaveprof.formats.run import Tolerance
from weaveprof.formats.vocab import Action, Check


@_blocking
def output(evidence: Evidence) -> _Found:
    """Instrumented outputs equal the original's, bit for bit or within the declared tolerance.

    Tells "the call is stateful" apart from "the kernel is not deterministic"
    (UI 1.6): the original runs twice and saves two calls each time. Only when
    both runs agree call for call, the two calls differ, and the instrumented
    build's two calls (where it saved them) agree with the original's, is it
    the call: an output that jumps between two values at random rarely lines
    up three times.
    """
    tolerance = evidence.tolerance
    mode = {"mode": "tolerance" if tolerance else "bitwise"}
    problems = _absent(evidence, Check.OUTPUT) + _too_few(evidence)
    if problems:
        unknown = {"orig_repeat_identical": None, "orig_rerun_identical": None}
        return mode | unknown, problems, _ENDED_EARLY
    repeat = rerun = True
    first, second = evidence.original
    for gpu in sorted(first):
        a, b = _saved(first[gpu]), _saved(second[gpu])
        early, late = sorted(a)
        for name in a[early]:
            a1, a2, b1, b2 = (_load(s[c][name]) for s in (a, b) for c in (early, late))
            across = _difference(a1, b1, tolerance) or _difference(a2, b2, tolerance)
            within = _difference(a1, a2, tolerance) or _difference(b1, b2, tolerance)
            rerun, repeat = rerun and not across, repeat and not within
            measured = {"gpu": gpu, "output": name}
            again = _instrumented_agrees(evidence, gpu, name, (early, a1), (late, a2))
            if within and not across and again:
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"output {name!r} differs between calls {early} and {late} of one run, "
                        "while the two runs of the original agree call for call",
                        Action.MAKE_CALL_REPEATABLE,
                        "agent",
                        where="run_once.py",
                        why="`call` changes something it reads, so each call starts from what the "
                        "one before left (UI 1.2 rule 1)",
                        measured={**measured, "calls": [early, late], **within},
                    )
                )
            elif across or within:
                beyond = " beyond the declared tolerance" if tolerance else ""
                problems.append(
                    _problem(
                        Check.OUTPUT,
                        f"the original kernel's output {name!r} differs{beyond} between runs "
                        "given the same input, or holds memory the kernel never writes "
                        "(allocated with `empty`)",
                        Action.DECLARE_TOLERANCE,
                        "user",
                        where="run.json:/tolerance",
                        measured={**measured, **(across or within)},
                    )
                )
            else:
                for run in evidence.instrumented:
                    saved = _saved(run[gpu])
                    changed = next(
                        (
                            (call, found)
                            for call in sorted(saved)
                            if (found := _difference(a1, _load(saved[call][name]), tolerance))
                        ),
                        None,
                    )
                    if changed:
                        problems.append(
                            _problem(
                                Check.OUTPUT,
                                f"the instrumented build's output {name!r} differs from the "
                                "original's, which agrees with itself",
                                Action.NONE,
                                "user",
                                measured={**measured, "call": changed[0], **changed[1]},
                            )
                        )
                        break
    summary: dict[str, Any] = {
        **mode,
        "orig_repeat_identical": repeat,
        "orig_rerun_identical": rerun,
    }
    if tolerance:
        summary["tolerance"] = tolerance.model_dump()
    if any(p.who == "user" for p in problems):
        then = (
            "Stop and show the user the problems marked who: user. The probes do not change "
            "a kernel's results by design: do not change the kernel, and do not set or loosen "
            "a tolerance yourself."
        )
    else:
        then = "Make `call` in run_once.py restore what it changes, then call again."
    return summary, problems, then


_ENDED_EARLY = "A run ended early or lost a GPU: read that run's run.log before calling again."


def _too_few(evidence: Evidence) -> list:
    """Runs that should have saved two calls' outputs and saved fewer."""
    found = []
    first, second = evidence.original
    for number, run in ((1, first), (3, evidence.instrumented[0]), (5, second)):
        for gpu, process in sorted(run.items()):
            calls = sorted(_saved(process))
            if len(calls) < 2:
                found.append(
                    _problem(
                        Check.OUTPUT,
                        f"run {number} saved the outputs of calls {calls} only, not of two calls",
                        Action.NONE,
                        "user",
                        measured={"gpu": gpu, "run": number, "calls": calls},
                    )
                )
    return found


def _instrumented_agrees(evidence: Evidence, gpu: str, name: str, *calls) -> bool:
    """Whether the instrumented build's outputs after the same calls equal the
    original's: what a stateful call does. True when it saved none to compare."""
    for run in evidence.instrumented:
        saved = _saved(run[gpu])
        if all(call in saved for call, _ in calls):
            return all(
                not _difference(_load(saved[call][name]), original, evidence.tolerance)
                for call, original in calls
            )
    return True


@dataclass(frozen=True)
class _Saved:
    path: Path
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _Array:
    raw: bytes
    dtype: str
    shape: tuple[int, ...]


def _saved(process: Process) -> dict[int, dict[str, _Saved]]:
    """The outputs one process saved: call number -> output name -> where it is."""
    return {
        int(call): {
            name: _Saved(process.directory / entry["file"], entry["dtype"], tuple(entry["shape"]))
            for name, entry in outputs.items()
        }
        for call, outputs in process.result.get("outputs", {}).items()
    }


def _load(saved: _Saved) -> _Array:
    return _Array(saved.path.read_bytes(), saved.dtype, saved.shape)


# Element types as the helper writes them (torch's names, or an array interface's
# typestr) that numpy reads directly.
_TORCH = {
    "torch.float64": "<f8",
    "torch.float32": "<f4",
    "torch.float16": "<f2",
    "torch.int64": "<i8",
    "torch.int32": "<i4",
    "torch.int16": "<i2",
    "torch.int8": "|i1",
    "torch.uint8": "|u1",
    "torch.bool": "|b1",
}


def _values(array: _Array) -> np.ndarray | None:
    """The elements as float64, or None for a type numpy cannot read (fp8, complex)."""
    if array.dtype == "torch.bfloat16":  # the top half of a float32
        return (np.frombuffer(array.raw, "<u2").astype(np.uint32) << 16).view("<f4").astype(float)
    try:
        kind = np.dtype(_TORCH.get(array.dtype, array.dtype))
    except TypeError:
        return None
    return np.frombuffer(array.raw, kind).astype(float) if kind.kind in "fiub" else None


def _difference(a: _Array, b: _Array, tolerance: Tolerance | None) -> dict[str, Any] | None:
    """None when equal: bit for bit, or within the tolerance. Otherwise where and by how much."""
    if (a.dtype, a.shape) != (b.dtype, b.shape) or len(a.raw) != len(b.raw):
        return {"dtype": [a.dtype, b.dtype], "shape": [list(a.shape), list(b.shape)]}
    if a.raw == b.raw:
        return None
    n = math.prod(a.shape)
    same = (
        np.frombuffer(a.raw, np.uint8).reshape(n, -1)
        == np.frombuffer(b.raw, np.uint8).reshape(n, -1)
    ).all(axis=1)
    x, y = _values(a), _values(b)
    if tolerance and x is not None and y is not None:
        with np.errstate(invalid="ignore"):
            near = np.abs(x - y) <= tolerance.atol + tolerance.rtol * np.abs(y)
        same |= near | (np.isnan(x) & np.isnan(y))
    if same.all():
        return None
    differ = ~same
    found: dict[str, Any] = {"elements_differing": int(differ.sum()), "of": n}
    if (
        x is None or y is None
    ):  # a type numpy cannot read: compared bit for bit, any tolerance aside
        at = int(np.argmax(differ))
        return {**found, "first_at": _index(at, a.shape), "compared": "bytes"}
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(differ, np.abs(x - y), 0.0)
        gap = np.nan_to_num(gap, nan=np.inf)
        relative = np.where(differ & (y != 0), gap / np.abs(y), 0.0)
    at = int(np.argmax(gap))
    return {
        **found,
        "max_abs_diff": _number(gap[at]),
        "max_rel_diff": _number(relative.max()),
        "at": _index(at, a.shape),
        "values": [_number(x[at]), _number(y[at])],
    }


def _index(flat: int, shape: tuple[int, ...]) -> list[int]:
    return [int(i) for i in np.unravel_index(flat, shape)] if shape else []


def _number(value: float) -> float | str:
    """A float JSON can hold: inf and nan as text."""
    value = float(value)
    return value if math.isfinite(value) else str(value)
