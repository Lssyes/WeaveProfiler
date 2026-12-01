"""Scope objects and call sites across functions, on hand-written source files.

Lines are named by the tag in their trailing comment, as in test_inject_local.
"""

import os
import re
from pathlib import Path

import pytest

from tests.conftest import DATA
from weaveprof import inject
from weaveprof.formats import probe as probe_format
from weaveprof.formats.feedback import Rejected
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.vocab import Action

CASES = DATA / "inject_scope"
HASH = "sha256:" + "0" * 64


def line(file: str, tag: str) -> int:
    name, offset = re.match(r"(\w+?)([+-]\d+)?$", tag).groups()
    lines = (CASES / file).read_text().split("\n")
    (found,) = [i for i, text in enumerate(lines, 1) if re.search(rf"//\s*{name}\s*$", text)]
    return found + int(offset or 0)


def plan(kernel: str, files: list[str], regions: list[tuple[str, str]], entry=None):
    """Plan with one single-line region per (file, tag); `entry` is (file, tag) or None."""
    document = {
        "kernel": kernel,
        "sources": {file: HASH for file in files},
        "regions": [
            {"name": f"p{i}", "file": file, "lines": [line(file, tag)] * 2}
            for i, (file, tag) in enumerate(regions)
        ],
    }
    if entry is not None:
        document["entry"] = {"file": entry[0], "line": line(*entry)}
    spec = ProbeSpec.model_validate(document)
    return inject.plan(spec, CASES)


def problems(kernel: str, files: list[str], regions: list[tuple[str, str]], entry=None):
    with pytest.raises(Rejected) as rejected:
        plan(kernel, files, regions, entry)
    return rejected.value.problems


def shape(scope, file: str):
    """A scope as (function, line, entry?, call sites, times called), lines as numbers."""
    assert scope.file == file
    return (scope.function, scope.line, scope.is_kernel_entry, scope.call_sites, scope.called_from)


def at(file: str, *tags: str) -> tuple[tuple[int, int], ...]:
    """Call statements, each given as "tag" or "first_tag..last_tag"."""
    pairs = [tag.split("..") for tag in tags]
    return tuple((line(file, pair[0]), line(file, pair[-1])) for pair in pairs)


def test_kernel_scope_goes_before_the_first_statement_of_the_entry():
    """The entry anchor is where the kernel starts, and a warp that returns
    early is still seen: so not at the first statement that needs it."""
    f = "entry_only.cu"
    result = plan("k_entry_only", [f], [(f, "work")])
    assert result.frontend == "cuda_cpp" and len(result.sites) == 2
    (scope,) = result.scopes
    assert shape(scope, f) == ("k_entry_only", line(f, "setup"), True, (), 0)


def test_direct_calls_are_wrapped_and_other_kernels_left_alone():
    f = "direct.cu"
    stage, kernel = plan("k_direct", [f], [(f, "stage_work")]).scopes
    assert shape(stage, f) == ("stage", line(f, "stage_work"), False, (), 2)
    calls = at(f, "call_one", "call_two_begin..call_two_end")
    assert shape(kernel, f) == ("k_direct", line(f, "before_calls"), True, calls, 0)


def test_chain_through_a_function_without_probes_is_followed_across_files():
    files = ["chain.cu", "chain_mid.cuh", "chain_leaf.cuh"]
    kernel, middle, leaf = plan("k_chain", files, [("chain_leaf.cuh", "leaf_work")]).scopes
    assert shape(kernel, "chain.cu") == (
        "k_chain", line("chain.cu", "call_middle"), True, at("chain.cu", "call_middle"), 0)
    mid = "chain_mid.cuh"
    assert shape(middle, mid) == ("middle", line(mid, "middle_if"), False, at(mid, "call_leaf"), 1)
    leaf_file = "chain_leaf.cuh"
    assert shape(leaf, leaf_file) == ("leaf", line(leaf_file, "leaf_work"), False, (), 1)


def test_chain_broken_by_a_file_missing_from_sources_asks_for_the_file():
    (problem,) = problems("k_chain", ["chain.cu", "chain_leaf.cuh"],
                          [("chain_leaf.cuh", "leaf_work")])
    assert "no chain of calls" in problem.what and "leaf" in problem.what
    assert (problem.where, problem.action) == ("probe.json:/regions/0", Action.ADD_SOURCE)


def test_calls_that_are_statements_of_their_own_are_wrapped():
    f = "expr_ok.cu"
    ready, kernel = plan("k_expr_ok", [f], [(f, "ready_work")]).scopes
    assert shape(ready, f) == ("ready", line(f, "ready_work"), False, (), 5)
    calls = at(f, "plain", "in_declaration", "in_assignment", "as_argument", "in_ref_lambda")
    assert shape(kernel, f) == ("k_expr_ok", line(f, "plain"), True, calls, 0)


def test_calls_inside_larger_statements_are_refused_one_by_one():
    f = "expr_bad.cu"
    found = problems("k_expr_bad", [f], [(f, "ready_work")])
    expected = [
        ("in_if", "part of a larger statement"),
        ("in_while", "part of a larger statement"),
        ("unbraced_body", "part of a larger statement"),
        ("in_value_lambda", "does not capture by reference"),
        ("shares_line", "shares its line"),
        ("in_return", "part of a larger statement"),
    ]
    assert [problem.measured["line"] for problem in found] == [line(f, tag) for tag, _ in expected]
    for problem, (_, message) in zip(found, expected, strict=True):
        assert message in problem.what and "ready" in problem.what
        assert (problem.where, problem.action) == ("probe.json:/regions/0", Action.MOVE)


def test_probe_inside_a_statement_that_calls_a_probed_function_is_refused():
    """While the callee runs, the caller's probe would write with a stale position."""
    f = "lambda_arg.cu"
    _, kernel = plan("k_lambda_arg", [f], [(f, "run_work")]).scopes
    assert kernel.call_sites == at(f, "call_begin..call_end")
    (problem,) = problems("k_lambda_arg", [f], [(f, "run_work"), (f, "inside_lambda")])
    assert "inside a statement that calls run_with" in problem.what
    assert (problem.where, problem.action) == ("probe.json:/regions/1", Action.MOVE)
    assert problem.measured["line"] == line(f, "call_begin")


def test_functions_are_found_by_name_whatever_the_spelling_of_the_call():
    f = "names.cu"
    regions = [(f, "tstage_work"), (f, "nstage_work"), (f, "over_int_work"), (f, "mstage_work")]
    tstage, nstage, over, mstage, kernel = plan("k_names", [f], regions).scopes
    assert shape(tstage, f) == ("tstage", line(f, "tstage_work"), False, (), 2)
    assert shape(nstage, f) == ("nstage", line(f, "nstage_work"), False, (), 1)
    # Both overloads are called by the same name, so both calls are wrapped;
    # only the overload that holds a probe gets a scope.
    assert shape(over, f) == ("over", line(f, "over_int_work"), False, (), 2)
    assert shape(mstage, f) == ("mstage", line(f, "mstage_work"), False, (), 1)
    calls = at(f, "call_template_args", "call_template_deduced", "call_qualified",
               "call_over_int", "call_over_float", "call_member")
    assert shape(kernel, f) == ("k_names", line(f, "call_template_args-1"), True, calls, 0)


@pytest.mark.parametrize("tag", ["pointer_work", "macro_work"])
def test_function_reached_only_through_a_pointer_or_a_macro_is_refused(tag):
    f = "hidden.cu"
    (problem,) = problems("k_hidden", [f], [(f, tag)])
    assert "no chain of calls" in problem.what
    assert (problem.where, problem.action) == ("probe.json:/regions/0", Action.ADD_SOURCE)


def test_a_pointer_call_next_to_a_visible_one_is_not_seen():
    """Not what one would want: the call through `fq` is left unwrapped. The
    tool cannot see it; the records check is what catches the result."""
    f = "hidden.cu"
    both, kernel = plan("k_hidden", [f], [(f, "both_work")]).scopes
    assert shape(both, f) == ("both_ways", line(f, "both_work"), False, (), 1)
    assert kernel.call_sites == at(f, "call_seen")


@pytest.mark.parametrize(
    ("kernel", "tag", "cycle"),
    [("k_rec", "rec_work", ["rec"]), ("k_ping", "ping_work", ["ping", "pong"])],
)
def test_recursion_is_refused(kernel, tag, cycle):
    f = "recursion.cu"
    (problem,) = problems(kernel, [f], [(f, tag)])
    assert "recursive" in problem.what
    assert sorted(problem.measured["functions"]) == cycle


def test_kernel_defined_twice_is_reported_with_both_places():
    f = "kernels.cu"
    (problem,) = problems("k_twice", [f], [(f, "twice_work")])
    assert "more than once" in problem.what
    assert problem.measured["definitions"] == [
        f"{f}:{line(f, 'twice_first')}",
        f"{f}:{line(f, 'twice_second')}",
    ]
    assert (problem.where, problem.action) == ("probe.json:/kernel", Action.NONE)
    assert problem.who == "user"


def test_kernel_that_is_not_in_the_sources_is_an_input_error():
    f = "kernels.cu"
    (problem,) = problems("k_missing", [f], [(f, "twice_work")])
    assert "no function named k_missing" in problem.what
    assert (problem.where, problem.action, problem.who) == (
        "probe.json:/kernel", Action.FIX_INPUT, "agent")


def test_scope_goes_inside_an_if_branch_that_holds_everything_else_before_the_if():
    f = "wrapped.cu"
    regions = [(f, "one_work"), (f, "two_fast_work"), (f, "two_slow_work")]
    one, two, kernel = plan("k_wrapped", [f], regions).scopes
    assert shape(one, f) == ("one_branch", line(f, "one_first_with_probe"), False, (), 1)
    assert shape(two, f) == ("two_branches", line(f, "two_if"), False, (), 1)
    calls = at(f, "call_one_branch", "call_two_branches")
    assert shape(kernel, f) == ("k_wrapped", line(f, "call_one_branch"), True, calls, 0)


def test_call_on_the_line_of_the_function_braces_is_refused():
    f = "wrapped.cu"
    (problem,) = problems("k_one_line", [f], [(f, "one_work")])
    assert "shares its line" in problem.what
    assert problem.measured["line"] == line(f, "one_line_body")


def test_scope_that_would_land_on_the_line_of_the_function_brace_is_refused():
    f = "wrapped.cu"
    (problem,) = problems("k_tight", [f], [(f, "tight_work")])
    assert "shares its line" in problem.what and "k_tight" in problem.what
    assert problem.measured["line"] == line(f, "tight_head")
    assert (problem.where, problem.action) == ("probe.json:/regions/0", Action.MOVE)


@pytest.mark.parametrize(
    ("example", "function", "scope_line"),
    [("01-gemm-v1", "wgmma_bf16_gemm", 83), ("02-gemm-v6", "kernel", 143)],
)
def test_gemm_examples_need_one_scope_in_the_kernel(example, function, scope_line):
    declared = probe_format.load(DATA / "examples" / example, DATA / "kernels")
    (scope,) = inject.plan(declared, DATA / "kernels").scopes
    assert (scope.function, scope.line, scope.is_kernel_entry) == (function, scope_line, True)
    assert scope.call_sites == () and scope.called_from == 0


@pytest.mark.skipif("WEAVEPROF_DEEPGEMM_DIR" not in os.environ, reason="needs a DeepGEMM checkout")
def test_megamoe_example_matches_the_hand_instrumented_prototype():
    """Run with WEAVEPROF_DEEPGEMM_DIR pointing at DeepGEMM commit 7292e7b.

    The call statements are the ones the design-stage prototype wrapped by
    hand. The scope lines of the two callees are later than the prototype's
    (199 and 79): the rule puts a scope before the first statement that needs
    it. The entry's goes before its first statement, one line above the
    prototype's.
    """
    checkout = Path(os.environ["WEAVEPROF_DEEPGEMM_DIR"])
    declared = probe_format.load(DATA / "examples" / "03-megamoe", checkout)
    core, kernel, barrier = inject.plan(declared, checkout).scopes
    moe = "deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh"
    assert shape(core, moe) == (
        "sm90_fp8_mega_moe_core", 534, False, ((542, 548), (616, 622), (2181, 2187)), 1)
    assert shape(kernel, moe) == ("sm90_fp8_mega_moe_l1_impl", 2324, True, ((2326, 2327),), 0)
    assert shape(barrier, "deep_gemm/include/deep_gemm/comm/barrier.cuh") == (
        "nvlink_barrier", 85, False, (), 3)


@pytest.mark.parametrize("kernel", ["k_both", "k_only"])
def test_call_in_a_macro_line_without_semicolon_is_refused(kernel):
    """Such a line may belong to the statement below it: nothing can follow it."""
    f = "prefix_calls.cu"
    (problem,) = problems(kernel, [f], [(f, "leaf_work")])
    assert "in a macro on a line of its own" in problem.what and "leaf" in problem.what
    tag = "in_macro_line" if kernel == "k_both" else "only_in_macro_line"
    assert problem.measured["line"] == line(f, tag)


@pytest.mark.parametrize(
    ("kernel", "probe", "passing"),
    [
        ("k_named_probe", "in_body", "pass_body"),
        ("k_named_call", "probed_work", "pass_calling_body"),
        ("k_const_ref", "in_const_ref", "pass_const_ref"),
        ("k_forwarding_ref", "in_forwarding_ref", "pass_forwarding_ref"),
        ("k_braces", "in_braces", "pass_braces"),
        ("k_parentheses", "in_parentheses", "pass_parentheses"),
        ("k_assigned", "in_assigned", "pass_assigned"),
    ],
)
def test_lambda_that_records_handed_to_a_call_by_name_is_refused(kernel, probe, passing):
    f = "named_lambda.cu"
    found = problems(kernel, [f], [(f, "run_work"), (f, probe)])
    assert [p.measured.get("lambda_") for p in found] == ["body"]
    assert found[0].measured["line"] == line(f, passing)
    assert "is given body" in found[0].what and found[0].action is Action.MOVE


@pytest.mark.parametrize(
    ("kernel", "probe", "passing", "name"),
    [
        ("k_through", "in_through", "pass_through", "outer"),
        ("k_copied", "in_copied", "pass_copied", "other"),
        ("k_member", "in_member", "pass_member", "box"),
    ],
)
def test_name_that_leads_to_a_lambda_that_records_is_refused(kernel, probe, passing, name):
    """Grown until nothing is added: a lambda naming one that records, a copy, a member."""
    f = "named_lambda.cu"
    (found,) = problems(kernel, [f], [(f, "run_work"), (f, probe)])
    assert found.measured["lambda_"] == name and found.measured["line"] == line(f, passing)


def test_lambda_that_records_kept_where_it_cannot_be_followed_refuses_every_wrapped_call():
    f = "named_lambda.cu"
    (found,) = problems("k_loose", [f], [(f, "run_work"), (f, "in_loose")])
    assert "cannot be checked" in found.what and found.measured["line"] == line(f, "pass_loose")


def test_value_returned_by_a_lambda_that_records_does_not_hold_it():
    f = "named_lambda.cu"
    _, kernel = plan("k_result", [f], [(f, "run_work"), (f, "in_result")]).scopes
    assert kernel.call_sites == at(f, "pass_result")


def test_lambda_that_records_but_is_called_by_the_caller_itself_is_fine():
    f = "named_lambda.cu"
    _, kernel = plan("k_named_called_here", [f], [(f, "run_work"), (f, "in_local_body")]).scopes
    assert kernel.call_sites == at(f, "pass_empty")




@pytest.mark.parametrize("tag", ["op_head", "op_work"])
def test_entry_names_an_operator_that_the_launched_kernel_runs(tag):
    """Any line of its definition names it. The launched function is left alone."""
    f = "entry.cu"
    result = plan("device_kernel", [f], [(f, "op_work"), (f, "leaf_work")], entry=(f, tag))
    leaf, op = result.scopes
    assert shape(op, f) == ("operator()", line(f, "op_first"), True, at(f, "op_calls_leaf"), 0)
    assert shape(leaf, f) == ("leaf", line(f, "leaf_work"), False, (), 1)  # called once


def test_entry_with_a_plain_name_need_not_be_the_kernel():
    f = "entry.cu"
    result = plan("runs_named", [f], [(f, "leaf_work")], entry=(f, "named_head"))
    leaf, named = result.scopes
    calls = at(f, "named_calls_leaf")
    assert shape(named, f)[:4] == ("named_entry", line(f, "named_first"), True, calls)


def test_without_entry_a_probe_in_an_operator_is_refused_with_a_hint():
    f = "entry.cu"
    found, again = problems("device_kernel", [f], [(f, "op_work")])  # its begin and its end
    assert found.what == again.what
    assert "not in a function with a plain name" in found.what and "entry" in found.what


@pytest.mark.parametrize("tag", ["not_a_function", "launch_runs_op-6"])
def test_entry_outside_any_function_is_refused(tag):
    f = "entry.cu"
    (found,) = problems("device_kernel", [f], [(f, "op_work")], entry=(f, tag))
    assert found.where == "probe.json:/entry/line" and found.action is Action.FIX_INPUT
    assert "not inside the definition of a function" in found.what


def test_probe_the_entry_does_not_reach_is_refused_naming_the_entry():
    f = "entry.cu"
    found, again = problems("runs_named", [f], [(f, "op_work")], entry=(f, "named_head"))
    assert found.what == again.what
    assert "not in a function with a plain name" in found.what


def test_probe_in_another_function_the_entry_does_not_reach():
    f = "entry.cu"
    (found,) = problems("device_kernel", [f], [(f, "named_first")], entry=(f, "op_head"))
    assert found.what.startswith("no chain of calls from operator() to named_entry")


def test_launched_kernel_not_in_the_sources_hints_at_entry():
    f = "entry.cu"
    (found,) = problems("not_defined_here", [f], [(f, "op_work")])
    assert "no function named not_defined_here" in found.what and "entry" in found.what
