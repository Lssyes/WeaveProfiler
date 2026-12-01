"""The output, records and overhead checks on made-up runs, and on runs broken on purpose."""

import json
from pathlib import Path

import numpy as np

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
from weaveprof import checks, decode
from weaveprof.formats import records
from weaveprof.formats.probe import FileLine
from weaveprof.formats.run import Tolerance
from weaveprof.formats.vocab import Action, Check

X = np.arange(12, dtype="<f4").reshape(3, 4)
CALLS = [500.0, 400.0, 300.0] + [100.0] * 16  # three warm-up calls, then sixteen timed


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
    return checks.Evidence(
        probe=fields.pop("probe", PROBE),
        plan=PLAN,
        tolerance=fields.pop("tolerance", None),
        warmup=3,
        original=(runs[0], runs[1]),
        instrumented=(runs[2], runs[3]),
        records=gpus if gpus is not None else {"0": decode.timeline_of(two_warps(), 2, PLAN)},
    )


def changed(array, at, value):
    out = array.copy()
    out[at] = value
    return out


# --- the list of checks ------------------------------------------------------


def test_each_check_is_named_by_its_word_and_listed_in_order(tmp_path):
    assert [c.__name__ for c in checks.CHECKS] == ["output", "records", "overhead"]
    found = evidence(tmp_path)
    results = [check(found) for check in checks.CHECKS]
    assert [r.check for r in results] == [Check.OUTPUT, Check.RECORDS, Check.OVERHEAD]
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


def test_more_issues_than_waits_is_not_a_failure(tmp_path):
    """Consumers that take turns (pingpong) each wait for part of the issues;
    from counts alone that cannot be told apart from an issue point in a loop."""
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
    assert checks.records(
        evidence(tmp_path, gpus={"0": timeline({0: producer, 1: consumer})})
    ).passed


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
        "basis": "call",
        "overhead_pct": 2.5,  # the median of 16 x 105 and 16 x 100 is 102.5
        "orig_drift_pct": 0.0,
        "by_gpu": {
            "0": {
                "orig_median_us": 100.0,
                "inst_median_us": 102.5,
                "overhead_pct": 2.5,
                "orig_drift_pct": 0.0,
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
    assert problem.measured["async_with_slot"] == ["tile"]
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
