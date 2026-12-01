"""probe.json: the examples load, and everything wrong with a file is reported at once.

tests/data/kernels holds the source the first two examples refer to. The
third refers to DeepGEMM, which is not copied here.
"""

import copy
import hashlib
import json
import os

import pytest

from tests.conftest import DATA
from weaveprof.formats import probe
from weaveprof.formats.feedback import Rejected
from weaveprof.formats.vocab import Action, Check

KERNELS = DATA / "kernels"
V6 = json.loads((DATA / "examples" / "02-gemm-v6" / "probe.json").read_text())
V6_FILE = "matmul-v6.cu"


def rejected(write_input, doc, source_dir=KERNELS):
    with pytest.raises(Rejected) as caught:
        probe.load(write_input("probe.json", doc), source_dir)
    return caught.value


@pytest.mark.parametrize("example", ["01-gemm-v1", "02-gemm-v6"])
def test_gemm_examples_load_and_match_the_kernels_in_the_repository(example):
    original = json.loads((DATA / "examples" / example / "probe.json").read_text())
    spec = probe.load(DATA / "examples" / example, KERNELS)
    assert json.loads(spec.model_dump_json(by_alias=True, exclude_unset=True)) == original


def test_example_contents():
    v1 = probe.load(DATA / "examples" / "01-gemm-v1", KERNELS)
    assert [r.name for r in v1.regions] == ["load_a", "load_b", "sync", "mma", "store"]
    assert v1.async_ops == ()

    v6 = probe.load(DATA / "examples" / "02-gemm-v6", KERNELS)
    assert [(r.name, r.role) for r in v6.regions].count(("mma", "math1")) == 1
    assert [(r.name, r.role) for r in v6.regions].count(("mma", "math2")) == 1
    assert [w.line for w in v6.async_ops[0].wait] == [216, 239]
    assert v6.async_ops[0].slot == "s"

    text = (DATA / "examples" / "03-megamoe" / "probe.json").read_text()
    moe = probe.ProbeSpec.model_validate_json(text, by_name=False)
    assert len(moe.sources) == 2 and len(moe.regions) == 11 and len(moe.async_ops) == 2
    assert moe.launch is None


def _set(path, value):
    def mutate(doc):
        target = doc
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _drop(*keys):
    def mutate(doc):
        for key in keys:
            del doc[key]

    return mutate


FIX, ROLE, ADD = Action.FIX_INPUT, Action.SET_ROLE, Action.ADD_SOURCE
GOOD_HASH = V6["sources"][V6_FILE]
VIOLATIONS = [
    ("unknown key", _set(["roles"], {"math1": "4-7"}), "/roles", FIX),
    ("python field name instead of key", _set(["async_ops"], []), "/async_ops", FIX),
    ("no kernel", _drop("kernel"), "/kernel", FIX),
    ("kernel with template", _set(["kernel"], "kernel<int>"), "/kernel", FIX),
    ("negative launch", _set(["launch"], -1), "/launch", FIX),
    ("lines reversed", _set(["regions", 0, "lines"], [9, 3]), "/regions/0/lines", FIX),
    ("empty role", _set(["regions", 0, "role"], ""), "/regions/0/role", FIX),
    ("line zero", _set(["async", 0, "issue", "line"], 0), "/async/0/issue/line", FIX),
    ("no wait point", _set(["async", 0, "wait"], []), "/async/0/wait", FIX),
    ("short hash", _set(["sources", V6_FILE], "sha256:3071ce"), f"/sources/{V6_FILE}", FIX),
    ("path leaves source dir", _set(["sources", "../x.cu"], GOOD_HASH), "/sources", FIX),
    ("nothing to probe", _drop("regions", "async"), "", FIX),
    ("same async name twice", _set(["async"], V6["async"] * 2), "/async/1/name", FIX),
    ("same name and role twice", _set(["regions", 4, "role"], "math1"), "/regions/4", ROLE),
    ("region file not in sources", _set(["regions", 0, "file"], "other.cu"), "/regions/0/file",
     ADD),
    ("wait file not in sources", _set(["async", 0, "wait", 1, "file"], "other.cu"),
     "/async/0/wait/1/file", ADD),
    ("entry file not in sources", _set(["entry"], {"file": "other.cu", "line": 3}), "/entry/file",
     ADD),
    ("entry line zero", _set(["entry"], {"file": V6_FILE, "line": 0}), "/entry/line", FIX),
    ("entry without a line", _set(["entry"], {"file": V6_FILE}), "/entry/line", FIX),
]


@pytest.mark.parametrize(
    ("mutate", "where", "action"),
    [case[1:] for case in VIOLATIONS],
    ids=[case[0] for case in VIOLATIONS],
)
def test_violation_is_reported_at_its_field(write_input, mutate, where, action):
    doc = copy.deepcopy(V6)
    mutate(doc)
    found = rejected(write_input, doc)
    assert [(p.where, p.action) for p in found.problems] == [(f"probe.json:{where}", action)]
    assert found.problems[0].check is Check.INPUT and found.problems[0].who == "agent"
    assert found.next == "Fix probe.json and call again."


def test_add_source_says_which_file(write_input):
    doc = copy.deepcopy(V6)
    doc["regions"][0]["file"] = "other.cu"
    assert rejected(write_input, doc).problems[0].to == {"file": "other.cu"}


@pytest.mark.parametrize("other_region", [0, 1], ids=["same region", "another region"])
def test_wrong_field_and_broken_rule_are_reported_in_one_round(write_input, other_region):
    """The case the user asked for: reversed lines and a file missing from
    sources come back together, each pointing at its own field."""
    doc = copy.deepcopy(V6)
    doc["regions"][0]["lines"] = [9, 3]
    doc["regions"][other_region]["file"] = "other.cu"
    found = rejected(write_input, doc)
    assert [(p.where, p.action) for p in found.problems] == [
        ("probe.json:/regions/0/lines", FIX),
        (f"probe.json:/regions/{other_region}/file", ADD),
    ]


def test_rules_skip_the_parts_that_cannot_be_read(write_input):
    doc = copy.deepcopy(V6)
    doc["regions"] = "all of them"
    doc["async"][0]["issue"] = 7
    doc["async"][0]["wait"][1]["file"] = "other.cu"
    found = rejected(write_input, doc)
    assert [(p.where, p.action) for p in found.problems] == [
        ("probe.json:/regions", FIX),
        ("probe.json:/async/0/issue", FIX),
        ("probe.json:/async/0/wait/1/file", ADD),
    ]


def test_stale_source_is_reported_in_the_same_round_and_keeps_its_warning(write_input, tmp_path):
    doc = copy.deepcopy(V6)
    doc["extra"] = 1
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / V6_FILE).write_text("// not the file the line numbers were read from")
    found = rejected(write_input, doc, tmp_path / "src")
    expected = ["probe.json:/extra", f"probe.json:/sources/{V6_FILE}"]
    assert [p.where for p in found.problems] == expected
    assert found.next.startswith("Fix probe.json and call again. Do not edit the hashes")


def _unreadable(tmp_path, kind):
    path = tmp_path / "probe.json"
    if kind == "directory":
        path.mkdir()
    elif kind == "no permission":
        path.write_text("{}")
        path.chmod(0)
    elif kind == "not utf-8":
        path.write_bytes(b"\xff\xfe{")
    elif kind == "not json":
        path.write_text("{not json")


@pytest.mark.parametrize("kind", ["missing", "directory", "no permission", "not utf-8", "not json"])
def test_a_file_that_cannot_be_read_is_one_problem_not_a_crash(tmp_path, kind):
    _unreadable(tmp_path, kind)
    if kind == "no permission" and os.access(tmp_path / "probe.json", os.R_OK):
        pytest.skip("running as a user that ignores file permissions")
    with pytest.raises(Rejected) as caught:
        probe.load(tmp_path, KERNELS)
    (problem,) = caught.value.problems
    assert (problem.where, problem.action) == ("probe.json:", Action.FIX_INPUT)


def _one_source(write_input, tmp_path, name: str, declared: bytes):
    digest = "sha256:" + hashlib.sha256(declared).hexdigest()
    doc = {"kernel": "k", "sources": {name: digest},
           "regions": [{"name": "r", "file": name, "lines": [1, 1]}]}
    (tmp_path / "src" / "sub").mkdir(parents=True)
    return write_input("probe.json", doc), tmp_path / "src", digest


def test_source_hashes_match(write_input, tmp_path):
    input_dir, source_dir, _ = _one_source(write_input, tmp_path, "sub/k.cu", b"void k() {}\n")
    (source_dir / "sub" / "k.cu").write_bytes(b"void k() {}\n")
    assert probe.load(input_dir, source_dir).kernel == "k"


def test_source_changed_reports_facts_and_suggests_no_repair(write_input, tmp_path):
    input_dir, source_dir, digest = _one_source(write_input, tmp_path, "sub/k.cu", b"void k() {}\n")
    (source_dir / "sub" / "k.cu").write_bytes(b"void k() { }\n")
    with pytest.raises(Rejected) as caught:
        probe.load(input_dir, source_dir)
    (problem,) = caught.value.problems
    assert problem.where == "probe.json:/sources/sub~1k.cu"
    assert problem.action is Action.NONE and problem.to is None and problem.why is None
    assert problem.measured["expected"] == digest != problem.measured["actual"]
    assert caught.value.next.startswith("Do not edit the hashes")


def test_source_missing(write_input, tmp_path):
    input_dir, source_dir, _ = _one_source(write_input, tmp_path, "k.cu", b"")
    with pytest.raises(Rejected) as caught:
        probe.load(input_dir, source_dir)
    assert "not found" in caught.value.problems[0].what
