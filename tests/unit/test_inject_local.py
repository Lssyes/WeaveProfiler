"""Placing probes inside one function, on hand-written source files.

Each case names lines by the tag in their trailing comment (`// tag`), with
an optional offset (`tag+1`).
"""

import os
import re
from pathlib import Path

import pytest

from tests.conftest import DATA
from weaveprof.formats.feedback import Rejected
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.vocab import Action
from weaveprof.frontends.base import SiteKind
from weaveprof.frontends.cuda_cpp import local
from weaveprof.frontends.cuda_cpp.tree import parse, parse_files

CASES = DATA / "inject_local"
HASH = "sha256:" + "0" * 64


def line(file: str, tag: str) -> int:
    name, offset = re.match(r"(\w+?)([+-]\d+)?$", tag).groups()
    lines = (CASES / file).read_text().split("\n")
    (found,) = [i for i, text in enumerate(lines, 1) if re.search(rf"//\s*{name}\s*$", text)]
    return found + int(offset or 0)


def spec(file: str, regions=(), ops=()) -> ProbeSpec:
    return ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {file: HASH},
            "regions": [
                {"name": f"p{i}", "file": file, "lines": [line(file, a), line(file, b)]}
                for i, (a, b) in enumerate(regions)
            ],
            "async": [
                {
                    "name": f"op{i}",
                    "issue": {"file": file, "line": line(file, issue)},
                    "wait": [{"file": file, "line": line(file, tag)} for tag in waits],
                    "slot": slot,
                }
                for i, (issue, waits, slot) in enumerate(ops)
            ],
        }
    )


def place(file: str, **what):
    declared = spec(file, **what)
    return local.place(declared, parse_files(declared.sources, CASES))


def problems(file: str, **what):
    with pytest.raises(Rejected) as rejected:
        place(file, **what)
    return rejected.value.problems


# file, first, last, the line the begin probe goes before, the line the end
# probe goes after, the loops around it (innermost first)
LEGAL = [
    ("plain.cu", "decl", "add", "decl", "add", []),
    ("plain.cu", "for_begin", "for_end", "for_begin-1", "for_end", []),
    ("plain.cu", "for_begin-1", "for_end", "for_begin-1", "for_end", []),
    ("plain.cu", "body_first", "body_last", "body_first", "body_last", [("for_begin", "for_end")]),
    ("plain.cu", "innermost", "innermost", "innermost", "innermost",
     [("inner_begin", "inner_end"), ("while_begin", "while_end")]),
    ("plain.cu", "two_on_line", "two_on_line", "two_on_line", "two_on_line", []),
    ("plain.cu", "split_begin", "split_end", "split_begin", "split_end", []),
    ("plain.cu", "if_head", "unbraced", "if_head", "unbraced", []),
    ("plain.cu", "constexpr_body", "constexpr_body", "constexpr_body", "constexpr_body", []),
    ("plain.cu", "comment_only", "last", "last", "last", []),
    ("preproc.cu", "fast_first", "fast_last", "fast_first", "fast_last", []),
    ("preproc.cu", "slow_first", "slow_last", "slow_first", "slow_last", []),
    ("preproc.cu", "deep_body", "deep_body", "deep_body", "deep_body", []),
    ("preproc.cu", "deep_other", "deep_other", "deep_other", "deep_other", []),
    ("preproc.cu", "deep_if", "deep_endif", "deep_if", "deep_endif", []),
    ("preproc.cu", "if_line", "endif_line", "if_line", "endif_line", []),
    ("preproc.cu", "wrapped_first", "wrapped_last", "wrapped_first", "wrapped_last", []),
    ("preproc.cu", "guarded", "guarded", "guarded", "guarded", []),
    ("macros.cu", "after_macro_header", "after_macro_header", "after_macro_header",
     "after_macro_header", []),
    ("macros.cu", "after_two_macros", "after_two_macros", "after_two_macros",
     "after_two_macros", []),
    # The macro call without a semicolon above it may be a prefix of the
    # statement (a pragma, an `if`): the probe goes above it, as with #pragma.
    ("macros.cu", "after_no_semicolon", "after_no_semicolon", "no_semicolon",
     "after_no_semicolon", []),
    ("macros.cu", "after_odd_asm", "after_odd_asm", "after_odd_asm", "after_odd_asm", []),
    ("macros.cu", "macro_loop_body", "macro_loop_body", "macro_loop_body", "macro_loop_body", []),
    ("jumps.cu", "loop_begin", "loop_end", "loop_begin", "loop_end", []),
    ("jumps.cu", "switch_begin", "switch_end", "switch_begin", "switch_end", []),
    ("jumps.cu", "label_line", "goto_line", "label_line", "goto_line", []),
    ("jumps.cu", "lambda_line", "call_lambda", "lambda_line", "call_lambda", []),
    ("lambdas.cu", "ref_body", "ref_body", "ref_body", "ref_body", []),
    ("lambdas.cu", "ref_begin", "ref_end", "ref_begin", "ref_end", []),
    ("lambdas.cu", "nested_body", "nested_body", "nested_body", "nested_body", []),
    ("lambdas.cu", "in_loop_body", "in_loop_body", "in_loop_body", "in_loop_body", []),
    ("lambdas.cu", "in_loop_call", "in_loop_call", "in_loop_call", "in_loop_call",
     [("loop_begin", "loop_end")]),
    ("broken.cu", "later_function", "later_function", "later_function", "later_function", []),
    # A macro name on a line of its own belongs to the statement below it, like #pragma.
    ("edges.cu", "bare_for_begin", "bare_for_end", "bare_for_begin-1", "bare_for_end", []),
    ("edges.cu", "bare_for_body", "bare_for_body", "bare_for_body", "bare_for_body",
     [("bare_for_begin", "bare_for_end")]),
    ("edges.cu", "p_decl", "bare_for_end", "p_decl", "bare_for_end", []),
    ("edges.cu", "after_if_macro", "after_if_macro", "after_if_macro-1", "after_if_macro", []),
    ("edges.cu", "call_for_begin", "call_for_end", "call_for_begin-1", "call_for_end", []),
    ("edges.cu", "pragma_for_begin", "pragma_for_end", "pragma_for_begin-1", "pragma_for_end", []),
    ("edges.cu", "far_prefix_for", "far_prefix_for", "far_prefix_for-3", "far_prefix_for", []),
    ("edges.cu", "plain_between", "plain_between", "plain_between", "plain_between", []),
    ("edges.cu", "call_local_method", "call_local_method", "call_local_method",
     "call_local_method", []),
    ("edges.cu", "in_macro_loop", "in_macro_loop", "in_macro_loop", "in_macro_loop",
     [("real_loop_begin", "real_loop_end")]),
    ("jumps.cu", "in_before", "in_goto", "in_before", "in_goto", []),
    ("jumps.cu", "in_case_body", "in_case_body", "in_case_body", "in_case_body", []),
    # Call-like macros alone on a line, whatever their spelling, are prefixes too.
    ("edges.cu", "op_pragma_for_begin", "op_pragma_for_end", "op_pragma_for_begin-1",
     "op_pragma_for_end", []),
    ("edges.cu", "lower_for_begin", "lower_for_end", "lower_for_begin-1", "lower_for_end", []),
    ("edges.cu", "more_decl", "op_pragma_for_end", "more_decl", "op_pragma_for_end", []),
    # A word alone in a comment or a string is not a prefix line.
    ("edges.cu", "after_note", "after_note", "after_note", "after_note", []),
    ("edges.cu", "after_raw", "after_raw", "after_raw", "after_raw", []),
    ("edges.cu", "under_for_begin", "under_for_end", "under_for_begin-1", "under_for_end", []),
    # A call-like line at the end of a braced block is not lifted over.
    ("edges.cu", "after_braced_call", "after_braced_call", "after_braced_call",
     "after_braced_call", []),
]

# file, first, last, part of the message, the suggested range (or None)
REFUSED = [
    ("plain.cu", "unbraced", "unbraced", "not whole statements", ("if_head", "unbraced")),
    ("plain.cu", "body_last", "for_end", "not whole statements", ("for_begin", "for_end")),
    ("plain.cu", "for_begin", "body_first", "not whole statements", ("for_begin", "for_end")),
    ("plain.cu", "add", "body_first", "not whole statements", ("add", "for_end")),
    ("plain.cu", "split_end", "split_end", "not whole statements", ("split_begin", "split_end")),
    ("plain.cu", "toplevel", "toplevel", "not inside a function body", None),
    ("plain.cu", "comment_only", "comment_only", "contain no code", None),
    ("plain.cu", "comment_only+1", "comment_only+1", "contain no code", None),
    ("plain.cu", "last+5", "last+5", "has only", None),
    ("preproc.cu", "before_if", "fast_first", "not whole statements", ("before_if", "endif_line")),
    ("preproc.cu", "fast_last", "slow_first", "not whole statements", ("if_line", "endif_line")),
    ("preproc.cu", "deep_body", "deep_other", "not whole statements", ("deep_if", "deep_endif")),
    ("preproc.cu", "else_line", "slow_last", "not whole statements", ("if_line", "endif_line")),
    ("preproc.cu", "slow_first", "deep_body", "not whole statements",
     ("slow_first", "deep_endif")),
    ("preproc.cu", "if_line", "if_line", "not whole statements", ("if_line", "endif_line")),
    ("macros.cu", "macro_body", "macro_body", "inside a macro definition", None),
    ("macros.cu", "no_semicolon", "no_semicolon", "belong to the statement below", None),
    ("macros.cu", "odd_asm", "odd_asm", "cannot read part of these lines", None),
    ("macros.cu", "first", "last", "cannot read part of these lines", None),
    ("macros.cu", "macro_loop_begin", "macro_loop_end", "jumps out", None),
    ("jumps.cu", "break_line", "break_line", "jumps out", None),
    ("jumps.cu", "continue_line", "loop_work", "jumps out", None),
    ("jumps.cu", "return_line", "return_line", "jumps out", None),
    ("jumps.cu", "goto_line", "goto_line", "jumps out", None),
    ("jumps.cu", "final_return", "final_return", "jumps out", None),
    ("jumps.cu", "after_label", "after_label", "not whole statements",
     ("label_line", "after_label")),
    ("jumps.cu", "case_one", "case_one", "a case label is jumped to", None),
    ("lambdas.cu", "value_body", "value_body", "does not capture by reference", None),
    ("lambdas.cu", "named_body", "named_body", "does not capture by reference", None),
    ("lambdas.cu", "none_body", "none_body", "does not capture by reference", None),
    ("lambdas.cu", "under_value_body", "under_value_body", "does not capture by reference", None),
    ("broken.cu", "before_split", "before_split", "lost track", None),
    ("broken.cu", "shared_body", "shared_body", "lost track", None),
    ("broken.cu", "after_split", "after_split", "lost track", None),
    ("broken.cu", "stray_else", "stray_else", "cannot read part of these lines", None),
    ("broken.cu", "before_macro_else", "before_macro_else", "lost track", None),
    ("broken.cu", "after_macro_else", "after_macro_else", "lost track", None),
    ("broken.cu", "buried_first", "buried_first", "lost track", None),
    ("broken.cu", "buried_last", "buried_last", "lost track", None),
    # A range cannot end in a line that belongs to the statement after it.
    ("edges.cu", "p_decl", "bare_for_begin-1", "belongs to the statement after",
     ("p_decl", "p_decl")),
    ("edges.cu", "before_pragma", "pragma_for_begin-1", "belongs to the statement after",
     ("before_pragma", "before_pragma")),
    ("edges.cu", "after_if_macro", "call_for_begin-1", "belongs to the statement after",
     ("after_if_macro", "after_if_macro")),
    ("edges.cu", "bare_for_begin-1", "bare_for_begin-1", "belong to the statement below", None),
    # A probe line cannot be inserted inside a comment or after a backslash.
    ("edges.cu", "after_comment_tail", "after_comment_tail", "middle of a comment", None),
    ("edges.cu", "after_comment_end-2", "after_comment_end-2", "middle of a comment", None),
    ("edges.cu", "after_backslash", "after_backslash", "ends in a backslash", None),
    ("edges.cu", "after_backslash-1", "after_backslash-1", "ends in a backslash", None),
    ("edges.cu", "in_local_method", "in_local_method", "member function of a local class", None),
    # Nothing may jump into a range past the probe in front of it.
    ("jumps.cu", "in_before", "in_after", "jumps into them", None),
    ("jumps.cu", "in_label", "in_after", "jumps into them", None),
    ("jumps.cu", "in_case", "in_case_body", "a case label is jumped to", None),
    ("edges.cu", "more_decl", "op_pragma_for_begin-1", "belongs to the statement after",
     ("more_decl", "more_decl")),
    ("edges.cu", "more_decl", "lower_for_begin-1", "belongs to the statement after",
     ("more_decl", "op_pragma_for_end")),
    # A call with no semicolon read as the body of an unbraced if or loop is
    # either that body or a macro of the statement below: no probe between.
    ("edges.cu", "after_if_body_call", "after_if_body_call", "body of an unbraced", None),
    ("edges.cu", "after_for_body_call", "after_for_body_call", "body of an unbraced", None),
    ("edges.cu", "after_while_body_call", "after_while_body_call", "body of an unbraced", None),
    ("edges.cu", "after_else_body_call", "after_else_body_call", "body of an unbraced", None),
    ("edges.cu", "after_if_body_macro", "after_if_body_macro", "not whole statements",
     ("macro_body_if", "after_if_body_macro")),
]


@pytest.mark.parametrize("case", LEGAL, ids=lambda c: f"{c[0]}:{c[1]}..{c[2]}")
def test_legal_region(case):
    file, first, last, before, after, loops = case
    begin, end = place(file, regions=[(first, last)])
    assert (begin.id, begin.line, begin.before) == (1, line(file, before), True)
    assert (end.id, end.line, end.before) == (2, line(file, after), False)
    assert [mark.kind for mark in begin.marks + end.marks] == [
        SiteKind.REGION_BEGIN,
        SiteKind.REGION_END,
    ]
    assert begin.marks[0].ref == end.marks[0].ref == "/regions/0"
    # The echoed text is that of the lines the probes go in front of and after:
    # a prefix line above the first statement, if there is one.
    source = (CASES / file).read_text().split("\n")
    assert begin.marks[0].text == source[line(file, before) - 1].strip()
    assert end.marks[0].text == source[line(file, after) - 1].strip()
    expected = tuple((line(file, a), line(file, b)) for a, b in loops)
    assert begin.loops == end.loops == expected


@pytest.mark.parametrize("case", REFUSED, ids=lambda c: f"{c[0]}:{c[1]}..{c[2]}")
def test_refused_region(case):
    file, first, last, message, suggestion = case
    (problem,) = problems(file, regions=[(first, last)])
    assert message in problem.what
    assert (problem.where, problem.action) == ("probe.json:/regions/0/lines", Action.MOVE)
    expected = suggestion and {"lines": [line(file, suggestion[0]), line(file, suggestion[1])]}
    assert problem.to == expected


def test_jump_is_reported_with_its_line():
    (problem,) = problems("jumps.cu", regions=[("continue_line", "loop_work")])
    assert problem.measured["line"] == line("jumps.cu", "continue_line")
    assert problem.measured["statement"].startswith("if (i == 1) continue;")


def test_points_put_one_probe_before_an_issue_and_two_around_a_wait():
    issue, wait_begin, wait_end = place("plain.cu", ops=[("for_begin", ["split_begin"], "acc")])
    assert (issue.line, issue.before) == (line("plain.cu", "for_begin-1"), True)
    assert (wait_begin.line, wait_begin.before) == (line("plain.cu", "split_begin"), True)
    assert (wait_end.line, wait_end.before) == (line("plain.cu", "split_end"), False)
    kinds = [site.marks[0].kind for site in (issue, wait_begin, wait_end)]
    assert kinds == [SiteKind.ISSUE, SiteKind.WAIT_BEGIN, SiteKind.WAIT_END]
    assert [site.marks[0].ref for site in (issue, wait_begin, wait_end)] == [
        "/async/0/issue",
        "/async/0/wait/0",
        "/async/0/wait/0",
    ]
    assert {site.slot for site in (issue, wait_begin, wait_end)} == {"acc"}


POINTS = [
    ("plain.cu", "split_end", "no statement starts on this line", "split_begin"),
    ("plain.cu", "two_on_line", "something follows the statement", None),
    ("plain.cu", "comment_only", "contains no code", None),
    ("plain.cu", "comment_only+1", "contains no code", None),
    ("plain.cu", "for_begin-1", "belongs to the statement below it", None),
    ("plain.cu", "toplevel", "not inside a function body", None),
    ("preproc.cu", "if_line", "no statement starts on this line", None),
    ("preproc.cu", "else_line", "no statement starts on this line", None),
    ("macros.cu", "macro_body", "inside a macro definition", None),
    ("lambdas.cu", "value_body", "does not capture by reference", None),
    ("jumps.cu", "return_line", "jumps out", None),
    ("broken.cu", "shared_body", "lost track", None),
    ("edges.cu", "bare_for_begin-1", "belongs to the statement below it", None),
    ("edges.cu", "after_comment_tail", "middle of a comment", None),
    ("edges.cu", "after_if_body_call", "body of an unbraced", None),
    ("jumps.cu", "in_label", "is a label", None),
]


@pytest.mark.parametrize("case", POINTS, ids=lambda c: f"{c[0]}:{c[1]}")
def test_refused_wait_point(case):
    file, tag, message, suggestion = case
    good = {"plain.cu": "decl", "preproc.cu": "before_if", "macros.cu": "after_two_macros",
            "lambdas.cu": "ref_body", "jumps.cu": "call_lambda", "broken.cu": "later_function",
            "edges.cu": "p_decl"}
    (problem,) = problems(file, ops=[(good[file], [tag], None)])
    assert message in problem.what
    assert problem.where == "probe.json:/async/0/wait/0/line"
    assert problem.to == (suggestion and {"line": line(file, suggestion)})


def test_jump_into_a_range_is_reported_with_the_line_of_the_goto():
    (problem,) = problems("jumps.cu", regions=[("in_before", "in_after")])
    assert problem.measured["line"] == line("jumps.cu", "in_goto")


def test_wait_point_below_a_macro_name_gets_its_probe_above_the_macro():
    _, wait_begin, wait_end = place("edges.cu", ops=[("p_decl", ["bare_for_begin"], None)])
    assert (wait_begin.line, wait_begin.before) == (line("edges.cu", "bare_for_begin-1"), True)
    assert (wait_end.line, wait_end.before) == (line("edges.cu", "bare_for_end"), False)


ODD_BYTES = (
    b"void helper(int);\n"  # 1
    b"void f(int n) {\n"  # 2
    b"    helper(0);\r    helper(1);\n"  # 3: a carriage return alone is not a line end
    b"    helper(2);\x0c\n"  # 4: nor is a form feed
    b"    helper(3); // \xe4\xb8\xad\xe6\x96\x87\r\n"  # 5: UTF-8 comment, CRLF
    b"    helper(4); // \xd6\xd0\xce\xc4\n"  # 6: a comment that is not UTF-8
    b"    helper(5);\n"  # 7
    b"}"  # 8: no line feed at the end of the file
)


def test_lines_are_counted_as_grep_and_sed_count_them(tmp_path):
    (tmp_path / "odd.cu").write_bytes(ODD_BYTES)
    assert parse(ODD_BYTES).line_count == ODD_BYTES.count(b"\n") + 1 == 8
    declared = ProbeSpec.model_validate(
        {
            "kernel": "f",
            "sources": {"odd.cu": HASH},
            "regions": [
                {"name": f"p{n}", "file": "odd.cu", "lines": [n, n]} for n in (3, 4, 5, 6, 7)
            ],
        }
    )
    sites = local.place(declared, parse_files(declared.sources, tmp_path))
    assert [(site.line, site.before) for site in sites] == [
        (n, before) for n in (3, 4, 5, 6, 7) for before in (True, False)
    ]
    texts = [site.marks[0].text for site in sites if site.before]
    assert texts[0] == "helper(0);\r    helper(1);"
    assert texts[1] == "helper(2);"
    assert texts[2] == "helper(3); // \u4e2d\u6587"
    assert texts[3].startswith("helper(4); // ") and "\ufffd" in texts[3]
    assert texts[4] == "helper(5);"


def test_an_issue_point_may_be_a_statement_that_returns():
    (issue, *_) = place("jumps.cu", ops=[("return_line", ["call_lambda"], None)])
    assert issue.line == line("jumps.cu", "return_line")


def test_declarations_that_share_a_place_share_the_probe():
    sites = place(
        "plain.cu",
        regions=[("call", "call")],
        ops=[("decl", ["call"], "acc"), ("add", ["call"], "acc")],
    )
    by_place = {(site.line, site.before): site for site in sites}
    assert len(sites) == 4  # around `call`, before `decl`, before `add`
    around = [by_place[(line("plain.cu", "call"), before)] for before in (True, False)]
    assert [[mark.ref for mark in site.marks] for site in around] == [
        ["/regions/0", "/async/0/wait/0", "/async/1/wait/0"]
    ] * 2
    assert [site.slot for site in around] == ["acc", "acc"]
    assert [site.id for site in sites] == [1, 2, 3, 4]


def test_shared_probe_cannot_record_two_different_slots():
    (problem,) = problems("plain.cu", ops=[("decl", ["call"], "acc"), ("add", ["call"], "n")])
    assert "different slots" in problem.what
    assert problem.measured == {"slots": ["acc", "n"]}


def test_regions_nest_but_do_not_cross():
    nested = place("plain.cu", regions=[("while_begin", "while_end"), ("inner_begin", "inner_end")])
    assert len(nested) == 4
    apart = place("plain.cu", regions=[("decl", "call"), ("add", "add")])
    assert len(apart) == 4
    (problem,) = problems("plain.cu", regions=[("decl", "call"), ("call", "add")])
    assert "cross" in problem.what and problem.where == "probe.json:/regions/1/lines"
    assert problem.measured == {"other": [line("plain.cu", "decl"), line("plain.cu", "call")]}


def test_every_bad_location_is_reported_in_one_go():
    found = problems(
        "plain.cu",
        regions=[("unbraced", "unbraced"), ("decl", "add"), ("toplevel", "toplevel")],
        ops=[("split_end", ["two_on_line"], None)],
    )
    assert [problem.where for problem in found] == [
        "probe.json:/regions/0/lines",
        "probe.json:/regions/2/lines",
        "probe.json:/async/0/issue/line",
        "probe.json:/async/0/wait/0/line",
    ]


def test_same_input_gives_the_same_sites():
    what = {"regions": [("decl", "add"), ("body_first", "body_last")],
            "ops": [("call", ["split_begin", "last"], "acc")]}
    assert place("plain.cu", **what) == place("plain.cu", **what)


@pytest.mark.parametrize("example", ["01-gemm-v1", "02-gemm-v6"])
def test_every_location_of_the_gemm_examples_is_legal(example):
    from weaveprof.formats import probe

    declared = probe.load(DATA / "examples" / example, DATA / "kernels")
    sites = local.place(declared, parse_files(declared.sources, DATA / "kernels"))
    marks = [mark for site in sites for mark in site.marks]
    waits = sum(len(op.wait) for op in declared.async_ops)
    assert len(marks) == 2 * len(declared.regions) + len(declared.async_ops) + 2 * waits
    assert all(Path(site.file).suffix == ".cu" for site in sites)


@pytest.mark.skipif("WEAVEPROF_DEEPGEMM_DIR" not in os.environ, reason="needs a DeepGEMM checkout")
def test_every_location_of_the_megamoe_example_is_legal():
    """Run with WEAVEPROF_DEEPGEMM_DIR pointing at DeepGEMM commit 7292e7b."""
    from weaveprof.formats import probe

    checkout = Path(os.environ["WEAVEPROF_DEEPGEMM_DIR"])
    declared = probe.load(DATA / "examples" / "03-megamoe", checkout)
    sites = local.place(declared, parse_files(declared.sources, checkout))
    # 11 regions, 2 issue points, and one wait line shared by both operations.
    assert len(sites) == 11 * 2 + 2 + 2
    shared = [site for site in sites if len(site.marks) == 2]
    assert [(site.line, site.before, site.slot) for site in shared] == [
        (984, True, "stage_idx"),
        (984, False, "stage_idx"),
    ]
    assert {mark.ref for site in shared for mark in site.marks} == {
        "/async/0/wait/0",
        "/async/1/wait/0",
    }
