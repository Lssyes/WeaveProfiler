"""The output, records and overhead checks on made-up runs, and on runs broken on purpose."""

import json
from dataclasses import replace as dataclasses_replace
from pathlib import Path

import numpy as np
import pytest

from tests.unit.test_decode import (
    A_,
    B_,
    C_,
    ISSUE,
    PLAN,
    PROBE,
    WAIT,
    WAIT_,
    A,
    B,
    C,
    make,
    two_warps,
)
from weaveprof import checks, decode, platforms
from weaveprof.formats import records
from weaveprof.formats.feedback import Rejected
from weaveprof.formats.probe import FileLine
from weaveprof.formats.run import Tolerance
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import ScopeSite
from weaveprof.model import Instance

X = np.arange(12, dtype="<f4").reshape(3, 4)
NO_SLOT = PROBE.model_copy(
    update={"async_ops": (PROBE.async_ops[0].model_copy(update={"slot": None}),)}
)
CALLS = [500.0, 400.0, 300.0] + [100.0] * 16  # three warm-up calls, then sixteen timed
H20 = platforms.load("h20")
TAGS = frozenset(s.id | (0 if s.before else records.TAG_END) for s in PLAN.sites)
# The profiled kernel as two builds compiled it: the probes add instructions,
# but no main ones, and no registers or shared memory.
ORIG_KERNEL = Instance(
    Path("k.o"), "_Z1kPf", "sm_90a", 128, 0, {"HGMMA": 4, "FFMA": 10}, frozenset()
)
INST_KERNEL = Instance(
    Path("k.o"), "_Z1kPf", "sm_90a", 128, 0, {"HGMMA": 4, "FFMA": 10, "STG": 6}, TAGS
)


def process(directory: Path, outputs: dict | None = None, call_us=CALLS, dtype=None):
    """A process directory as the helper leaves it: outputs[call][name] = array."""
    directory.mkdir(parents=True)
    saved = {}
    for call, arrays in (outputs or {}).items():
        saved[str(call)] = {}
        for name, array in arrays.items():
            file = f"{name}.{call}.bin"
            (directory / file).write_bytes(np.ascontiguousarray(array).tobytes())
            saved[str(call)][name] = {
                "file": file,
                "dtype": dtype or array.dtype.str,
                "shape": list(array.shape),
                "bytes": array.nbytes,
            }
    result = {"pid": 1, "device": {"ordinal": 0}, "call_us": list(call_us), "outputs": saved}
    json.dumps(result)  # what the helper writes is JSON
    return checks.Process(directory, result)


def evidence(tmp_path, orig=((X, X), (X, X)), inst=(X, X), times=None, gpus=None, **fields):
    """Runs 1 and 5 save outputs (calls 4, 5), run 3 saves them, run 4 only times."""
    times = times or {}
    runs = []
    for number, pair in ((1, orig[0]), (5, orig[1]), (3, inst), (4, None)):
        outputs = {4: {"C": pair[0]}, 5: {"C": pair[1]}} if pair else None
        runs.append(
            {
                "0": process(
                    tmp_path / f"run{number}",
                    outputs,
                    times.get(number, CALLS),
                    fields.pop(f"dtype{number}", None) or fields.get("dtype"),
                )
            }
        )
    fields.pop("dtype", None)
    timeline = dataclasses_replace(
        decode.timeline_of(two_warps(), 2, PLAN),
        block=(64, 1, 1),
        dynamic_shared=fields.pop("dynamic_shared", 0),
    )
    return checks.Evidence(
        probe=fields.pop("probe", PROBE),
        plan=fields.pop("plan", PLAN),
        tolerance=fields.pop("tolerance", None),
        warmup=3,
        original=(runs[0], runs[1]),
        instrumented=(runs[2], runs[3]),
        records=gpus if gpus is not None else {"0": timeline},
        platform=H20,
        kernel=fields.pop("kernel", (ORIG_KERNEL, INST_KERNEL)),
    )


def changed(array, at, value):
    out = array.copy()
    out[at] = value
    return out


# --- the list of checks ------------------------------------------------------


def test_each_check_is_named_by_its_word_and_listed_in_order(tmp_path):
    names = ["output", "records", "overhead", "structure", "occupancy"]
    assert [c.__name__ for c in checks.CHECKS] == names
    found = evidence(tmp_path)
    results = [check(found) for check in checks.CHECKS]
    assert [r.check for r in results] == [Check(n) for n in names]
    assert all(r.passed and r.summary["pass"] and r.next is None for r in results)


# --- output -------------------------------------------------------------------


def test_identical_outputs_pass_bit_for_bit(tmp_path):
    result = checks.output(evidence(tmp_path))
    assert result.passed
    assert result.summary == {
        "pass": True,
        "mode": "bitwise",
        "orig_repeat_identical": True,
        "orig_rerun_identical": True,
    }


def test_a_call_that_changes_its_input_is_the_agents_to_fix(tmp_path):
    """Broken on purpose: each call adds to C. Both runs agree call for call."""
    later = X + 1
    result = checks.output(evidence(tmp_path, orig=((X, later), (X, later)), inst=(X, later)))
    (problem,) = result.problems
    assert problem.action == Action.MAKE_CALL_REPEATABLE and problem.who == "agent"
    assert problem.where == "run_once.py" and problem.measured["calls"] == [4, 5]
    assert problem.measured["elements_differing"] == 12 and problem.measured["max_abs_diff"] == 1.0
    assert result.summary["orig_repeat_identical"] is False
    assert result.summary["orig_rerun_identical"] is True
    assert "restore" in result.next


def test_runs_of_the_original_that_differ_are_the_users_to_judge(tmp_path):
    other = changed(X, (2, 3), 99.0)
    result = checks.output(evidence(tmp_path, orig=((X, X), (other, other))))
    (problem,) = result.problems
    assert problem.action == Action.DECLARE_TOLERANCE and problem.who == "user"
    assert problem.where == "run.json:/tolerance" and problem.measured["at"] == [2, 3]


def test_outputs_flipping_between_two_results_are_not_called_stateful(tmp_path):
    """UI 1.6: a kernel jumping between two results (AMD MegaMoE) must not be
    taken for a stateful call; that needs both runs to agree call for call."""
    other = changed(X, 0, 5.0)
    result = checks.output(evidence(tmp_path, orig=((X, other), (other, X))))
    (problem,) = result.problems
    assert problem.action == Action.DECLARE_TOLERANCE and problem.who == "user"


def test_probes_that_change_the_output_stop_the_call(tmp_path):
    """Broken on purpose: the instrumented build writes a different value."""
    wrong = changed(X, (1, 2), 0.5)
    result = checks.output(evidence(tmp_path, inst=(X, wrong)))
    (problem,) = result.problems
    assert problem.action == Action.NONE and problem.who == "user" and problem.check == Check.OUTPUT
    m = problem.measured
    assert m["call"] == 5 and m["at"] == [1, 2] and m["values"] == [6.0, 0.5]
    assert m["max_abs_diff"] == 5.5 and m["elements_differing"] == 1 and m["of"] == 12
    assert "do not change the kernel" in result.next and result.summary["orig_rerun_identical"]


def test_a_declared_tolerance_lets_small_differences_pass_and_says_so(tmp_path):
    near = X * (1 + 1e-4)
    tolerance = Tolerance(rtol=1e-3, atol=0.0)
    result = checks.output(evidence(tmp_path, inst=(near, near), tolerance=tolerance))
    assert result.passed and result.summary["mode"] == "tolerance"
    assert result.summary["tolerance"] == {"rtol": 1e-3, "atol": 0.0}
    far = checks.output(evidence(tmp_path / "far", inst=(X * 1.01, X), tolerance=tolerance))
    assert not far.passed and far.problems[0].measured["max_rel_diff"] > 1e-3


def test_bit_for_bit_tells_minus_zero_and_zero_apart_and_a_tolerance_does_not(tmp_path):
    zero, minus = np.zeros(4, "<f4"), np.array([-0.0, 0, 0, 0], "<f4")
    assert not checks.output(
        evidence(tmp_path / "a", orig=((zero, zero),) * 2, inst=(minus, zero))
    ).passed
    tolerance = Tolerance(rtol=0.0, atol=0.0)
    assert checks.output(
        evidence(tmp_path / "b", orig=((zero, zero),) * 2, inst=(minus, zero), tolerance=tolerance)
    ).passed


def test_nan_in_the_same_place_is_equal(tmp_path):
    a = np.array([1.0, np.nan], "<f4")
    other_nan = a.copy()
    other_nan.view("<u4")[1] += 1  # another NaN payload: equal only within a tolerance
    assert checks.output(evidence(tmp_path / "a", orig=((a, a),) * 2, inst=(a, a))).passed
    tolerance = Tolerance(rtol=0.0, atol=0.0)
    kwargs = {"orig": ((a, a),) * 2, "inst": (other_nan, a), "tolerance": tolerance}
    assert checks.output(evidence(tmp_path / "b", **kwargs)).passed


def test_bfloat16_is_read_as_numbers(tmp_path):
    def bf16(values):  # the top half of each float32
        return (np.asarray(values, "<f4").view("<u4") >> 16).astype("<u2")

    good, bad = bf16([1.0, 2.0, 3.0]), bf16([1.0, 2.0, 3.5])
    result = checks.output(
        evidence(tmp_path, orig=((good, good),) * 2, inst=(bad, good), dtype="torch.bfloat16")
    )
    (problem,) = result.problems
    assert problem.measured["values"] == [3.0, 3.5] and problem.measured["at"] == [2]


def test_a_type_numpy_cannot_read_is_compared_bit_for_bit_even_with_a_tolerance(tmp_path):
    good = np.array([1, 2, 3, 4], np.uint8)
    bad = changed(good, 2, 9)
    result = checks.output(
        evidence(
            tmp_path,
            orig=((good, good),) * 2,
            inst=(bad, good),
            dtype="torch.float8_e4m3fn",
            tolerance=Tolerance(rtol=1.0, atol=1.0),
        )
    )
    (problem,) = result.problems
    assert problem.measured["compared"] == "bytes" and problem.measured["first_at"] == [2]


def test_an_output_whose_shape_changed_is_reported_with_both_shapes(tmp_path):
    result = checks.output(evidence(tmp_path, inst=(X.reshape(4, 3), X)))
    (problem,) = result.problems
    assert problem.measured["shape"] == [[3, 4], [4, 3]]


# --- records ------------------------------------------------------------------


def timeline(segments, n=2):
    return decode.timeline_of(make(segments, n), 2, PLAN)


def test_records_of_a_well_formed_run_pass_with_their_numbers(tmp_path):
    result = checks.records(evidence(tmp_path))
    assert result.passed
    assert result.summary == {
        "pass": True,
        "total": 14,
        "unpaired": 0,
        "full_warps": 0,
        "warps_without_exit_anchor": 0,
        "never_executed": [],
        "out_of_order": 0,
        "unknown": 0,
        "unwrapped_warps": 0,
        "stale_warps": 0,
        "back_to_back_issues": 0,
        "flags": [],
    }


PRODUCER = {"records": [(110, A, 0), (120, ISSUE, 0), (130, A_, 0)], "end": 200}


def test_a_declaration_that_never_ran_is_named_and_entry_gets_a_reminder(tmp_path):
    consumer = {"records": [(105, B, 0), (170, B_, 0)], "end": 200}  # no wait_data, no wait
    gpus = {"0": timeline({0: PRODUCER, 1: consumer})}
    result = checks.records(evidence(tmp_path, gpus=gpus))
    assert result.summary["never_executed"] == ["/regions/2", "/async/0/wait/0"]
    assert [p.where for p in result.problems] == [
        "probe.json:/regions/2",
        "probe.json:/async/0/wait/0",
    ]
    assert all(p.action == Action.MOVE and p.who == "agent" for p in result.problems)
    assert "wait_data" in result.problems[0].what and "entry" not in result.next
    with_entry = PROBE.model_copy(update={"entry": FileLine(file="k.cu", line=9)})
    again = checks.records(evidence(tmp_path / "e", gpus=gpus, probe=with_entry))
    assert "`entry`" in again.next


def test_a_declaration_run_on_one_gpu_only_counts_as_run(tmp_path):
    consumer = {"records": [(105, B, 0), (170, B_, 0)], "end": 200}
    gpus = {
        "0": timeline({0: PRODUCER, 1: consumer}),
        "1": decode.timeline_of(two_warps(), 2, PLAN),
    }
    assert checks.records(evidence(tmp_path, gpus=gpus)).passed


def test_begins_without_ends_fail(tmp_path):
    broken = {"records": [(110, A, 0), (115, A, 0), (120, ISSUE, 0), (130, A_, 0)], "end": 200}
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: broken, 1: consumer})}))
    (problem,) = result.problems
    assert problem.where == "probe.json:/regions/0" and problem.measured == {
        "unpaired": 1,
        "executions": 1,
    }
    assert result.summary["unpaired"] == 1


def test_waits_with_no_issue_in_their_cta_fail(tmp_path):
    """Two waits on slot 0, one issue on it: the issue point runs too rarely."""
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (151, WAIT, 0),
            (155, WAIT_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: PRODUCER, 1: consumer})}))
    (problem,) = result.problems
    assert problem.where == "probe.json:/async/0/issue" and problem.action == Action.MOVE
    assert problem.measured["issued"] == 1 and problem.measured["waits"] == 2
    assert problem.measured["without_issue"] == 1 and result.summary["unpaired"] == 1


def test_more_issues_than_waits_is_not_a_failure_without_a_slot(tmp_path):
    """Consumers that take turns (pingpong) each wait for part of the issues;
    with no `slot`, counts alone cannot tell that apart from an issue point in
    a loop (with a slot they can: see the back-to-back tests)."""
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (121, ISSUE, 0), (130, A_, 0)],
        "end": 200,
    }
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    gpus = {"0": timeline({0: producer, 1: consumer})}
    assert checks.records(evidence(tmp_path, gpus=gpus, probe=NO_SLOT)).passed


def test_a_full_segment_asks_to_record_less_and_names_what_wrote_most(tmp_path):
    two = make(
        {
            0: {**PRODUCER, "closed": False, "full": True, "lost": 6},
            1: {
                "records": [
                    (105, B, 0),
                    (125, C, 0),
                    (126, WAIT, 0),
                    (135, WAIT_, 0),
                    (150, C_, 0),
                    (170, B_, 0),
                ],
                "end": 200,
            },
        },
        2,
    )
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(two, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.action == Action.WIDEN and problem.who == "agent"
    assert problem.measured["most_lost"] == [{"gpu": "0", "cta": 0, "warp": 0, "lost": 6}]
    most = problem.measured["most_records"]
    assert most[0] == {"declaration": "probe.json:/regions/0", "records": 2, "loops": []}
    assert result.summary["full_warps"] == 1 and result.summary["warps_without_exit_anchor"] == 0


def test_a_warp_without_exit_anchor_is_the_users_to_look_at(tmp_path):
    cut = make({0: {**PRODUCER, "closed": False}, 1: {"records": [], "end": 200}}, 2)
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(cut, 2, PLAN)}))
    problems = {p.action: p for p in result.problems}
    assert problems[Action.NONE].who == "user"
    assert problems[Action.NONE].measured == {
        "warps": 1,
        "first": [{"gpu": "0", "cta": 0, "warp": 0}],
    }
    assert "show the user" in result.next


def test_the_recorders_flags_fail_the_check(tmp_path):
    flagged = make(
        {
            0: {**PRODUCER, "flags": records.FLAG_UNWRAPPED},
            1: {"records": [], "end": 200, "flags": records.FLAG_STALE},
        },
        2,
    )
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(flagged, 2, PLAN)}))
    moved = [p for p in result.problems if p.action == Action.MOVE and "warps" in p.measured]
    assert {p.measured["warps"] for p in moved} == {1}
    assert any("did not wrap" in p.what for p in moved) and any("lambda" in p.what for p in moved)
    assert result.summary["unwrapped_warps"] == 1 and result.summary["stale_warps"] == 1


def test_warps_that_saw_different_launches_fail_only_with_entry(tmp_path):
    uneven = make(
        {0: {**PRODUCER, "launches": 1}, 1: {"records": [], "end": 200, "launches": 2}}, 2
    )
    gpus = {"0": decode.timeline_of(uneven, 2, PLAN)}
    with_entry = PROBE.model_copy(update={"entry": FileLine(file="k.cu", line=9)})
    result = checks.records(evidence(tmp_path, gpus=gpus, probe=with_entry))
    entry = [p for p in result.problems if p.where == "probe.json:/entry"]
    assert entry and entry[0].action == Action.FIX_INPUT
    assert entry[0].measured == {"warps_by_launches": {"0": {"1": 1, "2": 1}}}
    without = checks.records(evidence(tmp_path / "n", gpus=gpus))
    assert not [p for p in without.problems if p.where == "probe.json:/entry"]


def test_records_out_of_time_order_name_the_probes_around_the_first(tmp_path):
    backwards = {"records": [(110, A, 0), (120, ISSUE, 0), (115, A_, 0)], "end": 200}
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: backwards, 1: consumer})}))
    (problem,) = result.problems
    assert problem.measured["first_between"] == [
        "k.cu:14 (issue /async/0/issue)",
        "k.cu:12 (region_end /regions/0)",
    ]


def test_ids_the_build_did_not_plant_are_the_users_to_look_at(tmp_path):
    odd = {"records": [*PRODUCER["records"], (140, 0x55, 0)], "end": 200}
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: odd, 1: consumer})}))
    (problem,) = result.problems
    assert problem.who == "user" and problem.measured == {"records": 1}


# --- overhead -----------------------------------------------------------------


def test_overhead_within_the_limit_passes_on_the_call_basis(tmp_path):
    result = checks.overhead(evidence(tmp_path, times={3: CALLS[:3] + [105.0] * 16}))
    assert result.passed
    assert result.summary == {
        "pass": True,
        "limit_pct": 10.0,
        "drift_limit_pct": 5.0,
        "basis": "call",
        "overhead_pct": 2.5,  # the median of 16 x 105 and 16 x 100 is 102.5
        "orig_drift_pct": 0.0,
        "call_overhead_pct": 2.5,
        "by_gpu": {
            "0": {
                "orig_median_us": 100.0,
                "inst_median_us": 102.5,
                "overhead_pct": 2.5,
                "orig_drift_pct": 0.0,
                "against_each_run_pct": [2.5, 2.5],
            }
        },
    }


def test_warm_up_calls_do_not_count(tmp_path):
    slow_start = [9000.0] * 3 + [100.0] * 16
    assert checks.overhead(evidence(tmp_path, times={3: slow_start, 4: slow_start})).passed


def test_overhead_over_the_limit_does_not_blame_the_probe_that_records_most(tmp_path):
    """Broken on purpose: the instrumented build is 15% slower. PR 04 measured
    that cost is not proportional to records: the feedback must not say the
    busiest probe is the expensive one, and must mention the per-CTA cost."""
    slow = CALLS[:3] + [115.0] * 16
    result = checks.overhead(evidence(tmp_path, times={3: slow, 4: slow}))
    (problem,) = result.problems
    assert problem.check == Check.OVERHEAD and problem.who == "agent"
    assert problem.action == Action.REMOVE and problem.to is None
    assert "15.0% longer" in problem.what
    assert problem.measured["basis"] == "call" and problem.measured["ctas_started"] == 1
    assert (
        "records_by_declaration" not in problem.measured
        and "async_with_slot" not in problem.measured
    )
    assert "cannot be read off the record counts" in result.next and "per CTA" in result.next


def test_faster_by_more_than_the_limit_also_fails(tmp_path):
    fast = CALLS[:3] + [80.0] * 16
    result = checks.overhead(evidence(tmp_path, times={3: fast, 4: fast}))
    assert not result.passed and "20.0% shorter" in result.problems[0].what


def test_an_original_that_varies_beyond_the_limit_is_reported_instead(tmp_path):
    result = checks.overhead(
        evidence(tmp_path, times={5: CALLS[:3] + [120.0] * 16, 3: CALLS[:3] + [140.0] * 16})
    )
    (problem,) = result.problems
    assert problem.who == "user" and problem.action == Action.NONE
    assert "+20.0%" in problem.what and result.summary["orig_drift_pct"] == 20.0


# --- review-15 ------------------------------------------------------------------


CONSUMER = {
    "records": [
        (105, B, 0),
        (125, C, 0),
        (126, WAIT, 0),
        (135, WAIT_, 0),
        (150, C_, 0),
        (170, B_, 0),
    ],
    "end": 200,
}


def test_grid_and_block_are_read_from_the_buffer():
    t = decode.timeline_of(make({0: PRODUCER}, 4, grid=(2, 1, 1), block=(64, 1, 1)), 2, PLAN)
    assert t.grid == (2, 1, 1) and t.block == (64, 1, 1) and t.n_segments == 4


def test_a_launch_that_matches_the_builds_constants_passes(tmp_path):
    buffer = make({0: PRODUCER, 1: CONSUMER}, 2, grid=(1, 1, 1), block=(64, 1, 1))
    gpus = {"0": decode.timeline_of(buffer, 2, PLAN)}
    assert checks.records(evidence(tmp_path, gpus=gpus)).passed


def test_blocks_of_more_warps_than_the_build_was_made_for_fail(tmp_path):
    """Three warps a block, built for two: warp 2 of CTA 0 writes into warp 0 of
    CTA 1's segment, and nothing else says so."""
    buffer = make({0: PRODUCER, 1: CONSUMER}, 4, grid=(1, 1, 1), block=(96, 1, 1))
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(buffer, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.who == "user" and problem.action == Action.NONE
    assert problem.measured == {"gpu": "0", "block": [96, 1, 1], "warps_per_cta": 3, "built_for": 2}


def test_a_grid_with_more_warps_than_segments_fails(tmp_path):
    """Six warps, four segments: the warps of the third CTA record nothing."""
    buffer = make({0: PRODUCER, 1: CONSUMER}, 4, grid=(3, 1, 1), block=(64, 1, 1))
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(buffer, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.measured == {"gpu": "0", "grid": [3, 1, 1], "warps": 6, "segments": 4}


def test_two_issues_on_one_slot_with_no_wait_between_fail(tmp_path):
    """With a slot, a slot is refilled only after a wait on it ended: two issues
    in a row on one slot mean the issue point runs more often than the slot is
    filled (UI 4.3's example: the issue inside a loop)."""
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (121, ISSUE, 0), (130, A_, 0)],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: producer, 1: CONSUMER})}))
    (problem,) = result.problems
    assert problem.where == "probe.json:/async/0/issue" and problem.action == Action.MOVE
    assert problem.measured["back_to_back"] == 1 and problem.measured["issued"] == 2
    assert result.summary["back_to_back_issues"] == 1
    # Review-15 recheck: two other causes, and the counts that tell them apart.
    assert "not declared in `wait`" in problem.what and "tell the slots apart" in problem.what
    assert problem.measured["issued_per_cta"] == {"min": 2, "median": 2, "max": 2}
    assert problem.measured["waits_per_warp"] == {"min": 1, "median": 1, "max": 1}


def test_consumers_taking_turns_refill_a_slot_only_after_a_wait(tmp_path):
    """Pingpong with a slot: warp 1 and warp 2 each wait for every other issue on slot 0."""
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (140, ISSUE, 0), (160, A_, 0)],
        "end": 200,
    }
    first = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    second = {
        "records": [
            (105, B, 0),
            (141, C, 0),
            (142, WAIT, 0),
            (150, WAIT_, 0),
            (155, C_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    buffer = make({0: producer, 1: first, 2: second}, 3)
    gpus = {"0": decode.timeline_of(buffer, 3, PLAN)}
    result = checks.records(evidence(tmp_path, gpus=gpus))
    assert result.passed and result.summary["back_to_back_issues"] == 0


def test_without_a_slot_an_issue_point_inside_a_loop_is_marked_not_failed(tmp_path):
    """No slot: two issues per CTA for one wait per warp, and a loop around the
    issue point that is not around the wait point. Marked, not failed."""
    import dataclasses

    sites = tuple(dataclasses.replace(s, loops=((13, 15),)) if s.id == 7 else s for s in PLAN.sites)
    plan = dataclasses.replace(PLAN, sites=sites)
    producer = {
        "records": [(110, A, 0), (120, ISSUE, 0), (121, ISSUE, 0), (130, A_, 0)],
        "end": 200,
    }
    gpus = {"0": timeline({0: producer, 1: CONSUMER})}
    result = checks.records(evidence(tmp_path, gpus=gpus, probe=NO_SLOT, plan=plan))
    assert result.passed
    assert result.summary["flags"] == [
        {
            "flag": "issued_more_often_than_waited",
            "declaration": "probe.json:/async/0/issue",
            "issued_per_cta": 2,
            "waits_per_warp": 1,
            "loops_around_the_issue_only": [[13, 15]],
        }
    ]
    plain = checks.records(evidence(tmp_path / "p", gpus=gpus, probe=NO_SLOT))
    assert plain.passed and plain.summary["flags"] == []


def test_overhead_lists_declarations_in_probe_order_with_what_bears_on_cost(tmp_path):
    slow = CALLS[:3] + [115.0] * 16
    result = checks.overhead(evidence(tmp_path, times={3: slow, 4: slow}))
    rows = result.problems[0].measured["declarations"]
    assert [r["declaration"] for r in rows] == [
        "probe.json:/regions/0",
        "probe.json:/regions/1",
        "probe.json:/regions/2",
        "probe.json:/async/0/issue",
        "probe.json:/async/0/wait/0",
    ]
    assert rows[0] == {
        "declaration": "probe.json:/regions/0",
        "loops": 0,
        "slot": False,
        "per_cta": 2.0,
    }
    assert rows[3]["slot"] is True and rows[3]["per_cta"] == 2.0


def test_overhead_fails_only_when_beyond_the_limit_against_both_original_runs(tmp_path):
    """Run 1 at 100 µs, run 5 at 104.5 µs (drift 4.5%), instrumented at 113 µs:
    +10.5% against the two together, but only +8.1% against run 5. Noise."""
    times = {5: CALLS[:3] + [104.5] * 16, 3: CALLS[:3] + [113.0] * 16, 4: CALLS[:3] + [113.0] * 16}
    result = checks.overhead(evidence(tmp_path, times=times))
    assert result.passed
    assert result.summary["by_gpu"]["0"]["against_each_run_pct"] == [13.0, 8.13]


def test_an_original_that_drifts_beyond_half_the_limit_is_not_judged(tmp_path):
    """Review 15 recheck: 6% of drift was within the old 10% bound; the bound is now 5%."""
    times = {5: CALLS[:3] + [106.0] * 16}
    result = checks.overhead(evidence(tmp_path, times=times))
    (problem,) = result.problems
    assert problem.who == "user" and "half the limit" in problem.what
    assert result.summary["orig_drift_pct"] == 6.0


def test_with_the_trace_the_kernels_own_times_are_compared(tmp_path):
    """UI 1.7: the kernel's durations from the trace decide; the calls are still shown.
    Calls +2.5% (diluted), the kernel itself +12% against both runs: fails."""
    found = evidence(tmp_path, times={3: CALLS[:3] + [105.0] * 16})
    with_trace = []
    runs = (*found.original, *found.instrumented)
    for run, ns in zip(runs, (50_000, 50_000, 56_000, 56_000), strict=True):
        with_trace.append(
            {g: dataclasses_replace(p, kernel_ns=np.full(16, ns)) for g, p in run.items()}
        )
    traced = dataclasses_replace(
        found, original=tuple(with_trace[:2]), instrumented=tuple(with_trace[2:])
    )
    result = checks.overhead(traced)
    assert result.summary["basis"] == "kernel" and result.summary["overhead_pct"] == 12.0
    assert result.summary["call_overhead_pct"] == 2.5
    assert result.summary["by_gpu"]["0"]["orig_median_us"] == 50.0
    (problem,) = result.problems
    assert problem.measured["basis"] == "kernel" and "the kernel" in problem.what


def test_a_stateful_call_needs_the_instrumented_build_to_agree_too(tmp_path):
    """Third witness: a stateful call makes the instrumented build's calls 4 and
    5 equal the original's 4 and 5. Here they come in the other order: random."""
    later = X + 1
    result = checks.output(evidence(tmp_path, orig=((X, later), (X, later)), inst=(later, X)))
    (problem,) = result.problems
    assert problem.action == Action.DECLARE_TOLERANCE and "never writes" in problem.what


def test_a_process_that_saved_too_few_calls_or_a_missing_gpu_is_a_problem(tmp_path):
    found = evidence(tmp_path)
    first, second = found.original
    short = checks.Process(
        first["0"].directory,
        {**first["0"].result, "outputs": {"4": first["0"].result["outputs"]["4"]}},
    )
    broken = dataclasses_replace(found, original=({"0": short}, second))
    (problem,) = checks.output(broken).problems
    assert problem.who == "user" and problem.measured == {"gpu": "0", "run": 1, "calls": [4]}
    missing = dataclasses_replace(found, original=(first, {}))
    (problem,) = checks.output(missing).problems
    assert problem.measured == {"gpu": "0", "run": 5}
    (problem,) = checks.overhead(missing).problems
    assert problem.measured == {"gpu": "0", "run": 5}


def test_unpaired_records_and_disorder_say_they_may_follow_from_a_flag(tmp_path):
    broken = {
        "records": [(110, A, 0), (115, A, 0), (120, ISSUE, 0), (130, A_, 0)],
        "end": 200,
        "flags": records.FLAG_UNWRAPPED,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: broken, 1: CONSUMER})}))
    unpaired = next(p for p in result.problems if "did not pair" in p.what)
    assert "may follow from" in unpaired.what


def test_waits_with_no_issue_mention_issues_from_another_cta(tmp_path):
    consumer = {
        "records": [
            (105, B, 0),
            (125, C, 0),
            (126, WAIT, 0),
            (135, WAIT_, 0),
            (150, C_, 0),
            (151, WAIT, 0),
            (155, WAIT_, 0),
            (170, B_, 0),
        ],
        "end": 200,
    }
    result = checks.records(evidence(tmp_path, gpus={"0": timeline({0: PRODUCER, 1: consumer})}))
    assert "another CTA" in result.problems[0].what


def test_with_full_segments_declarations_without_records_are_named_in_that_problem(tmp_path):
    """Capacity 64 on H20: `store` comes last, so its records were the ones lost. That is
    not a reason to move it: say so in the full-segment problem instead of apart."""
    full = make(
        {
            0: {**PRODUCER, "closed": False, "full": True, "lost": 6},
            1: {"records": [(105, B, 0), (170, B_, 0)], "end": 200},
        },
        2,
    )
    result = checks.records(evidence(tmp_path, gpus={"0": decode.timeline_of(full, 2, PLAN)}))
    (problem,) = result.problems
    assert problem.action == Action.WIDEN
    assert "without records" in problem.what and "lost" in problem.what
    # Review-17: capacity is the tool's, sized from the counting run; say what the agent can do.
    assert "counting run" in problem.what and "out of that loop" in problem.what
    assert "more room" not in problem.what
    assert problem.measured["no_records"] == ["probe.json:/regions/2", "probe.json:/async/0/wait/0"]
    assert result.summary["never_executed"] == ["/regions/2", "/async/0/wait/0"]


# --- the compiled kernel: which instance, structure, occupancy (PR 11) ----------


def kernel(**changes):
    return dataclasses_replace(INST_KERNEL, **changes)


def test_the_probed_instance_is_found_by_its_probes_not_by_its_name():
    """UI 2.4 item 9: with `entry`, every instance of the library's kernel has the
    name; only the one running the probed function holds this plan's probes. The
    same code in an object and in the program it is linked into is one instance."""
    library = [
        kernel(name="_Z13device_kernelI1AEvv", probes=frozenset()),
        kernel(name="_Z13device_kernelI1BEvv", probes=frozenset({0x7FF0})),  # not this plan's
        kernel(name="_Z13device_kernelI1CEvv"),
        kernel(name="_Z13device_kernelI1CEvv", file=Path("prog")),  # linked: same code
        kernel(name="_Z13device_kernelI1CEvv", arch="sm_80"),  # never runs on the device
    ]
    original = [
        dataclasses_replace(k, probes=frozenset(), instructions=ORIG_KERNEL.instructions)
        for k in library
    ]
    orig, inst = checks.compiled_kernel(original, library, PLAN, H20)
    assert inst.name == orig.name == "_Z13device_kernelI1CEvv"
    assert (inst.arch, inst.probes, orig.probes) == ("sm_90a", TAGS, frozenset())
    # The best architecture the device runs wins over the others.
    plain = [kernel(arch="sm_90"), kernel(arch="sm_90a", registers=120)]
    assert checks.compiled_kernel([ORIG_KERNEL], plain, PLAN, H20)[1].registers == 120


def test_an_instance_that_only_calls_an_instrumented_function_is_not_the_profiled_one():
    """Review 19 item 1: another kernel calling the instrumented function holds this
    plan's probes too. The profiled kernel runs the entry function: it holds the
    entry anchor, or a probe of the entry function."""
    # The entry function (lines 5-9) holds no probe: only the anchor tells them apart.
    plan = dataclasses_replace(PLAN, scopes=(ScopeSite("k", "k.cu", 5, True, (), (5, 9), 0),))
    entry = kernel(probes=TAGS | {records.TAG_OPEN})
    caller = kernel(name="_Z2l2v")
    assert checks.compiled_kernel([ORIG_KERNEL], [caller, entry], plan, H20)[1] is entry
    with pytest.raises(Rejected) as rejected:
        checks.compiled_kernel([ORIG_KERNEL], [caller], plan, H20)
    (problem,) = rejected.value.problems
    assert "0 compiled kernels" in problem.what
    assert [c["name"] for c in problem.measured["not_running_the_entry"]] == [caller.name]
    # The entry function holds probe 1 (line 10): that tells them apart as well.
    plan = dataclasses_replace(PLAN, scopes=(ScopeSite("k", "k.cu", 5, True, (), (5, 10), 0),))
    calls_only = kernel(name="_Z2l2v", probes=TAGS - {1})
    assert checks.compiled_kernel([ORIG_KERNEL], [calls_only, INST_KERNEL], plan, H20)[1] is (
        INST_KERNEL
    )


def test_more_than_one_probed_instance_or_none_is_reported_not_guessed():
    two = [kernel(name="_Z1kILi1EEvv"), kernel(name="_Z1kILi2EEvv")]
    with pytest.raises(Rejected) as rejected:
        checks.compiled_kernel([ORIG_KERNEL], two, PLAN, H20)
    (problem,) = rejected.value.problems
    assert (problem.check, problem.action, problem.who) == (Check.INPUT, Action.NONE, "agent")
    assert [c["name"] for c in problem.measured["candidates"]] == ["_Z1kILi1EEvv", "_Z1kILi2EEvv"]
    assert "2 compiled kernels hold this run's probes" in problem.what
    with pytest.raises(Rejected, match="0 compiled kernels"):
        checks.compiled_kernel([ORIG_KERNEL], [kernel(probes=frozenset())], PLAN, H20)
    # Same name, different code in two files: not one instance either.
    with pytest.raises(Rejected, match="2 compiled kernels"):
        checks.compiled_kernel(
            [ORIG_KERNEL], [kernel(), kernel(file=Path("old.o"), registers=90)], PLAN, H20
        )
    with pytest.raises(Rejected) as rejected:
        checks.compiled_kernel([], [INST_KERNEL], PLAN, H20)
    assert rejected.value.problems[0].measured["build"] == "original"


def test_structure_counts_only_main_instructions(tmp_path):
    result = checks.structure(evidence(tmp_path))
    assert result.passed
    assert result.summary["main_instructions"] == {"orig": 4, "inst": 4}
    assert result.summary["by_instruction"] == {"HGMMA": {"orig": 4, "inst": 4}}
    # Shown, never checked (review 19): barriers, and probes compiled away.
    assert result.summary["sync_instructions"] == {
        "SYNCS": {"orig": 0, "inst": 0},
        "BAR": {"orig": 0, "inst": 0},
    }
    assert result.summary["missing_probes"] == []
    moved = kernel(instructions={"HGMMA": 4, "SYNCS": 3}, probes=TAGS - {1})
    shown = checks.structure(evidence(tmp_path / "s", kernel=(ORIG_KERNEL, moved)))
    assert shown.passed and shown.summary["sync_instructions"]["SYNCS"] == {"orig": 0, "inst": 3}
    assert shown.summary["missing_probes"] == [
        {"id": 1, "file": "k.cu", "line": 10, "before": True}
    ]
    fewer = kernel(instructions={"HGMMA": 3, "UTMALDG": 1})
    result = checks.structure(evidence(tmp_path / "b", kernel=(ORIG_KERNEL, fewer)))
    assert not result.passed and result.next
    assert [(p.check, p.who, p.measured) for p in result.problems] == [
        (Check.STRUCTURE, "user", {"instruction": "HGMMA", "orig": 4, "inst": 3}),
        (Check.STRUCTURE, "user", {"instruction": "UTMALDG", "orig": 0, "inst": 1}),
    ]


def test_occupancy_with_the_launchs_shared_memory_is_exact(tmp_path):
    """64 threads a CTA, 128 registers a thread: 8 CTAs by registers. 136 registers
    fit 7. With 25 KB of dynamic shared memory 8 fit by shared memory: fewer. With
    40 KB only 5 fit by shared memory either way: the same."""
    more = kernel(registers=136)
    tight = checks.occupancy(
        evidence(tmp_path, kernel=(ORIG_KERNEL, more), dynamic_shared=25 << 10)
    )
    assert tight.summary["ctas_per_sm"] == {"orig": 8, "inst": 7}
    (problem,) = tight.problems
    assert (problem.check, problem.who, problem.measured["resource"]) == (
        Check.OCCUPANCY,
        "user",
        "registers",
    )
    assert "7 CTAs fit on a compute unit, 8 before" in problem.what
    loose = checks.occupancy(
        evidence(tmp_path / "b", kernel=(ORIG_KERNEL, more), dynamic_shared=40 << 10)
    )
    assert loose.passed and loose.summary["ctas_per_sm"] == {"orig": 5, "inst": 5}


def test_occupancy_counts_with_the_recorded_launchs_shared_memory(tmp_path):
    """The records carry the launch's shared memory (review 19): 126 -> 128 registers
    is the same allocation; 16 more bytes of static shared memory with no dynamic
    fit as many CTAs (8 by registers), so it passes: only fewer fails."""
    same = checks.occupancy(evidence(tmp_path, kernel=(kernel(registers=126), INST_KERNEL)))
    assert same.passed and same.summary["dynamic_shared"] == 0
    shared = checks.occupancy(evidence(tmp_path / "c", kernel=(ORIG_KERNEL, kernel(shared=16))))
    assert shared.passed and shared.summary["ctas_per_sm"] == {"orig": 8, "inst": 8}


def test_occupancy_needs_a_block_size(tmp_path):
    zeros = decode.timeline_of(two_warps(), 2, PLAN)
    result = checks.occupancy(evidence(tmp_path, gpus={"0": zeros}))
    assert not result.passed and "no block size" in result.problems[0].what


def test_more_registers_outweighed_by_another_limit_pass(tmp_path):
    """100 KB of static shared memory fits 2 CTAs; 136 registers would still fit 7 by
    registers. Fewer is not the result."""
    big = 100 << 10
    pair = (dataclasses_replace(ORIG_KERNEL, shared=big), kernel(registers=136, shared=big))
    result = checks.occupancy(evidence(tmp_path, kernel=pair))
    assert result.passed and result.summary["ctas_per_sm"] == {"orig": 2, "inst": 2}


# --- the profiled kernel's launches in the trace (review 18; UI 1.8 item 1) ---------


def test_launches_fit_the_traced_calls_or_are_reported():
    assert checks.launches_per_call({7: 16, 8: 16}, 16, None) == (1, [])
    assert checks.launches_per_call({7: 32}, 16, 1) == (2, [])
    n, problems = checks.launches_per_call({7: 16, 8: 15, 9: 0}, 16, None)
    assert n is None
    assert [(p.check, p.who, p.measured["pid"]) for p in problems] == [
        (Check.OVERHEAD, "user", 8),
        (Check.OVERHEAD, "user", 9),
    ]
    n, problems = checks.launches_per_call({7: 16, 8: 32}, 16, None)
    assert n is None and "different number" in problems[0].what
    # More than one a call: `launch` must say which, and be below that number.
    n, (problem,) = checks.launches_per_call({7: 32}, 16, None)
    assert (n, problem.check, problem.who, problem.where) == (
        2,
        Check.INPUT,
        "agent",
        "probe.json:/launch",
    )
    assert "launch 2" in checks.launches_per_call({7: 32}, 16, 2)[1][0].what
