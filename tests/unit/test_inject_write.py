"""Writing the instrumented copy and its diff (UI 1.5).

Each case names lines by the tag in their trailing comment (`// tag`).
"""

import difflib
import os
import re
from pathlib import Path

import pytest

from tests.conftest import DATA
from weaveprof import inject
from weaveprof.formats import probe as probe_format
from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import Mark, ProbeSite, RecorderConstants, SiteKind
from weaveprof.frontends.cuda_cpp import instrument

CASES = DATA / "inject_write"
SCOPE_CASES = DATA / "inject_scope"
HASH = "sha256:" + "0" * 64
FINAL = RecorderConstants(counting=False, n_segments=8, launch=0, segment_log2=4, warps_per_cta=1)
COUNTING = RecorderConstants(
    counting=True, n_segments=64, launch=0, segment_log2=0, warps_per_cta=0
)
# A line the tool inserts: one macro of the recorder, maybe a comment after it.
INSERTED = re.compile(r"^\s*WP_(KERNEL_SCOPE|SCOPE|OUT|IN|REC|REC_SLOT)\(.*\);( {2}// .*)?$")


def line(directory: Path, file: str, tag: str) -> int:
    lines = (directory / file).read_text().split("\n")
    (found,) = [i for i, text in enumerate(lines, 1) if re.search(rf"//\s*{tag}\s*$", text)]
    return found


def meet_plan():
    f = "meet.cu"

    def at(tag):
        return line(CASES, f, tag)

    spec = ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {f: HASH},
            "regions": [
                {"name": "call", "file": f, "lines": [at("first_call")] * 2},
                {"name": "wait", "file": f, "lines": [at("wait_here")] * 2},
                {"name": "leaf", "file": f, "lines": [at("leaf_work")] * 2},
            ],
            "async": [
                {
                    "name": "op",
                    "issue": {"file": f, "line": at("issue_here")},
                    "wait": [{"file": f, "line": at("wait_here")}],
                    "slot": "stage",
                }
            ],
        }
    )
    return inject.plan(spec, CASES)


def written(tmp_path: Path, plan, constants=FINAL) -> dict[str, str]:
    inject.write(plan, tmp_path, constants)
    return {name: (tmp_path / name).read_text() for name in plan.originals}


def body(text: str) -> str:
    """The file below the recorder's text."""
    return text[text.index("#endif  // WP_RECORDER_CUH\n") + len("#endif  // WP_RECORDER_CUH\n") :]


def test_things_that_meet_on_a_line_come_in_the_planned_order(tmp_path):
    """In front: scope object, probe, save. After: restore, probe. "After line
    9" before "in front of line 10". A shared probe names both declarations."""
    text = written(tmp_path, meet_plan())["meet.cu"]
    expected = """\
__global__ void k(int n, int stage) {
    WP_KERNEL_SCOPE();
    WP_REC(1);  // /regions/0 region_begin
    WP_OUT();
    leaf(n);                            // first_call
    WP_IN();
    WP_REC(0x80000002);  // /regions/0 region_end
    WP_REC_SLOT(7, (stage));  // /async/0/issue issue
    helper(stage);                      // issue_here
    WP_REC_SLOT(3, (stage));  // /regions/1 region_begin, /async/0/wait/0 wait_begin
    helper(n);                          // wait_here
    WP_REC_SLOT(0x80000004, (stage));  // /regions/1 region_end, /async/0/wait/0 wait_end
    WP_OUT();
    leaf(
        n);                             // split_call_end
    WP_IN();
}
"""
    assert body(text).endswith(expected)
    assert "    WP_SCOPE();\n    WP_REC(5);  // /regions/2 region_begin\n" in body(text)


def chain_plan():
    files = ["chain.cu", "chain_mid.cuh", "chain_leaf.cuh"]
    at = line(SCOPE_CASES, "chain_leaf.cuh", "leaf_work")
    spec = ProbeSpec.model_validate(
        {
            "kernel": "k_chain",
            "sources": {f: HASH for f in files},
            "regions": [{"name": "leaf", "file": "chain_leaf.cuh", "lines": [at, at]}],
        }
    )
    return inject.plan(spec, SCOPE_CASES)


@pytest.mark.parametrize(
    ("make", "source_dir"), [(meet_plan, CASES), (chain_plan, SCOPE_CASES)], ids=["meet", "chain"]
)
def test_taking_out_what_was_inserted_gives_the_original_back(tmp_path, make, source_dir):
    """Byte for byte, in every file written: the three files of the chain too."""
    plan = make()
    for name, text in written(tmp_path, plan).items():
        original = (source_dir / name).read_text()
        start = text.index("#define WP_NSEGMENTS")
        end = text.index("#endif  // WP_RECORDER_CUH\n") + len("#endif  // WP_RECORDER_CUH\n")
        rows = (text[:start] + text[end:]).split("\n")
        assert "\n".join(row for row in rows if not INSERTED.match(row)) == original


@pytest.mark.parametrize(
    ("head", "below"),
    [
        (["#pragma once", "int x;"], 2),
        (["// licence", "/* more", "   licence */", "", "#pragma once", "int x;"], 6),
        (["#ifndef GUARD_H", "#define GUARD_H", "int x;", "#endif"], 3),
        (["/* licence */", "#ifndef GUARD_H", "#  define GUARD_H 1", "int x;"], 4),
        (["#ifndef GUARD_H", "#define OTHER", "int x;"], 1),
        (["#include <cstdint>", "int x;"], 1),
        (["int x;"], 1),
    ],
)
def test_recorder_goes_below_pragma_once_or_an_include_guard(head, below):
    assert instrument._top([row.encode() for row in head]) == below


def test_writing_again_starts_from_the_original(tmp_path):
    plan = meet_plan()
    once = written(tmp_path / "once", plan, FINAL)
    twice = tmp_path / "twice"
    written(twice, plan, COUNTING)
    assert written(twice, plan, FINAL) == once
    assert "#define WP_COUNT_ONLY 1" not in once["meet.cu"]


def test_counting_build_differs_only_in_its_constants(tmp_path):
    final = written(tmp_path / "final", meet_plan(), FINAL)["meet.cu"]
    counting = written(tmp_path / "count", meet_plan(), COUNTING)["meet.cu"]
    assert body(final) == body(counting)
    assert "#define WP_COUNT_ONLY 1" in counting


def test_line_endings_are_kept(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "meet.cu").write_bytes((CASES / "meet.cu").read_bytes().replace(b"\n", b"\r\n"))
    plan = inject.plan(meet_plan_spec_for(source), source)
    inject.write(plan, tmp_path / "copy", FINAL)
    rows = (tmp_path / "copy" / "meet.cu").read_bytes().split(b"\n")
    assert all(row.endswith(b"\r") for row in rows[:-1]) and rows[-1] == b""


def meet_plan_spec_for(source: Path) -> ProbeSpec:
    f = "meet.cu"
    return ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {f: HASH},
            "regions": [{"name": "call", "file": f, "lines": [line(CASES, f, "first_call")] * 2}],
        }
    )


def test_diff_shows_only_the_inserted_lines_of_the_touched_files(tmp_path):
    plan = meet_plan()
    written(tmp_path, plan)
    text = inject.diff(CASES, tmp_path, plan)
    assert text.startswith("--- a/meet.cu\n+++ b/meet.cu\n")
    changed = [
        row for row in text.split("\n") if row[:1] in ("+", "-") and row[:3] not in ("+++", "---")
    ]
    assert all(row.startswith("+") for row in changed)
    probes = [row for row in changed if INSERTED.match(row[1:])]
    assert len(probes) == 7 + 2 + 2 + 2  # probes, scope objects, saves, restores


def test_probe_id_must_leave_the_recorders_tags_alone():
    mark = Mark(SiteKind.REGION_BEGIN, "/regions/0", "x")
    site = ProbeSite(0x0800_0000, "f.cu", 3, True, (mark,), None, ())
    with pytest.raises(ValueError, match="outside"):
        instrument._probe(site)


@pytest.mark.skipif("WEAVEPROF_DEEPGEMM_DIR" not in os.environ, reason="needs a DeepGEMM checkout")
def test_megamoe_example_is_written_into_both_files(tmp_path):
    """Run with WEAVEPROF_DEEPGEMM_DIR pointing at DeepGEMM commit 7292e7b."""
    checkout = Path(os.environ["WEAVEPROF_DEEPGEMM_DIR"])
    declared = probe_format.load(DATA / "examples" / "03-megamoe", checkout)
    plan = inject.plan(declared, checkout)
    texts = written(tmp_path, plan)
    assert sorted(texts) == sorted(declared.sources)
    rows = [row for text in texts.values() for row in body(text).split("\n")]
    probes = [row for row in rows if re.match(r"^\s*WP_REC(_SLOT)?\(", row)]
    assert len(probes) == len(plan.sites) == 2 * 11 + 4
    assert sum(row.strip() == "WP_OUT();" for row in rows) == 4
    assert sum(row.strip() == "WP_IN();" for row in rows) == 4
    assert sum(row.strip() == "WP_KERNEL_SCOPE();" for row in rows) == 1
    assert sum(row.strip() == "WP_SCOPE();" for row in rows) == 2
    assert all(text.count("#endif  // WP_RECORDER_CUH") == 1 for text in texts.values())


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (["x\n", "y\n"], ["x\n", "+\n", "y\n"]),
        (["a\n"] * 5, ["a\n"] * 5 + ["b\n"]),
        ([], ["n\n"]),
        ([f"{i}\n" for i in range(20)], [f"{i}\n" for i in range(20) if i != 9] + ["z\n"]),
    ],
)
def test_diff_is_written_as_difflib_writes_it(old, new):
    """Where difflib's junk heuristic does not come in (files under 200 lines)."""
    assert "".join(inject._unified(old, new, "f")) == "".join(
        difflib.unified_diff(old, new, "a/f", "b/f")
    )


def test_a_line_as_common_as_a_brace_is_not_taken_for_junk():
    old = ["}\n"] * 150 + ["x\n"] + ["}\n"] * 150
    new = ["}\n"] * 150 + ["x\n", "+\n"] + ["}\n"] * 150
    changed = [row for row in inject._unified(old, new, "f") if row[:1] in ("+", "-")]
    assert changed == ["--- a/f\n", "+++ b/f\n", "++\n"]


def test_diff_shows_the_recorder_as_one_line_and_keeps_the_constants(tmp_path):
    plan = meet_plan()
    written(tmp_path, plan)
    text = inject.diff(CASES, tmp_path, plan)
    added = [row for row in text.split("\n") if row.startswith("+") and not row.startswith("+++")]
    assert sum("// [the recorder:" in row for row in added) == 1
    assert "+#define WP_NSEGMENTS 8u" in added and "+#define WP_SEGMENT_LOG2 4" in added
    assert not any("WP_RECORDER_CUH" in row for row in added)
    assert len(added) == 6 + 1 + 13  # constants, the recorder, what goes into the code


# A source with what text mode hides: a byte order mark, CRLF line ends, tab
# indentation, UTF-8 outside ASCII, a form feed, and no line feed at the end.
AWKWARD = (
    "\ufeff#pragma once\r\n"
    "// Grüße, 你好 \x0c a form feed in a comment\r\n"
    "void helper(int);\r\n"
    "\r\n"
    "__device__ void leaf(int n) {\r\n"
    "\thelper(n); // leaf_work\r\n"
    "}\r\n"
    "\r\n"
    "/* café */\r\n"
    "__global__ void k(int n, int stage) {\r\n"
    "\tleaf(n); // first_call\r\n"
    "\thelper(stage); // issue_here\r\n"
    "\thelper(n); // wait_here\r\n"
    "}"
).encode()


def awkward_plan(source: Path):
    (source / "awkward.cu").write_bytes(AWKWARD)
    lines = AWKWARD.decode().split("\n")

    def at(tag):
        (found,) = [i for i, row in enumerate(lines, 1) if row.rstrip("\r").endswith(f"// {tag}")]
        return found

    f = "awkward.cu"
    spec = ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {f: HASH},
            "regions": [
                {"name": "call", "file": f, "lines": [at("first_call")] * 2},
                {"name": "leaf", "file": f, "lines": [at("leaf_work")] * 2},
            ],
            "async": [
                {
                    "name": "op",
                    "issue": {"file": f, "line": at("issue_here")},
                    "wait": [{"file": f, "line": at("wait_here")}],
                    "slot": "stage",
                }
            ],
        }
    )
    return inject.plan(spec, source)


def test_every_byte_not_inserted_is_the_original(tmp_path):
    """Read and compared as bytes, not text: the line ends, tabs, non-ASCII
    bytes, the form feed, the byte order mark and the missing last line feed
    all come back as they were."""
    source = tmp_path / "src"
    source.mkdir()
    plan = awkward_plan(source)
    inject.write(plan, tmp_path / "copy", FINAL)
    data = (tmp_path / "copy" / "awkward.cu").read_bytes()
    assert data.startswith(b"\xef\xbb\xbf#pragma once\r\n#define WP_NSEGMENTS")
    rows = data.split(b"\n")
    start = rows.index(b"#define WP_NSEGMENTS 8u\r")
    end = rows.index(b"#endif  // WP_RECORDER_CUH\r") + 1
    rest = rows[:start] + rows[end:]
    kept = [row for row in rest if not INSERTED.match(row.decode().rstrip("\r"))]
    assert b"\n".join(kept) == AWKWARD
    inserted = [row for row in rows[end:] if INSERTED.match(row.decode().rstrip("\r"))]
    assert inserted and all(row.endswith(b"\r") and row.startswith(b"\t") for row in inserted)
    assert b"\tWP_REC_SLOT(5, (stage));  // /async/0/issue issue\r" in inserted


def test_diff_counts_lines_as_the_tool_does(tmp_path):
    """The form feed does not start a line, the recorder in CRLF is still one
    line, and the original is the plan's even if the file changed since."""
    source = tmp_path / "src"
    source.mkdir()
    plan = awkward_plan(source)
    inject.write(plan, tmp_path / "copy", FINAL)
    (source / "awkward.cu").write_bytes(b"changed after planning\n")
    text = inject.diff(source, tmp_path / "copy", plan)
    rows = text.split("\n")
    changed = [row for row in rows if row[:1] in ("+", "-") and row[:3] not in ("+++", "---")]
    assert all(row.startswith("+") for row in changed)
    assert sum("// [the recorder:" in row for row in changed) == 1
    assert not any("WP_RECORDER_CUH" in row for row in changed)
    # The diff's line number of a context line is the tool's line number of it.
    issue = AWKWARD.decode().split("\n").index("\thelper(stage); // issue_here\r") + 1
    numbered, old = {}, 0
    for row in rows:
        if row.startswith("@@"):
            old = int(row.split()[1][1:].split(",")[0])
        elif row[:1] in (" ", "-") and old:
            numbered[row[1:]] = old
            old += 1
    assert numbered["\thelper(stage); // issue_here\r"] == issue

