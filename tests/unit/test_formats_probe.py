"""probe.json: the three examples load, and every rule rejects its violation.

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

V6 = json.loads((DATA / "examples" / "02-gemm-v6" / "probe.json").read_text())
V6_FILE = "matmul-v6.cu"


def test_examples_load(example_dir):
    spec = probe.load(example_dir)
    assert spec.phases or spec.async_ops


def test_examples_round_trip(example_dir):
    original = json.loads((example_dir / "probe.json").read_text())
    spec = probe.load(example_dir)
    assert json.loads(spec.model_dump_json(by_alias=True, exclude_unset=True)) == original


def test_example_contents():
    v1 = probe.load(DATA / "examples" / "01-gemm-v1")
    assert [p.name for p in v1.phases] == ["load_a", "load_b", "sync", "mma", "store"]
    assert v1.async_ops == ()

    v6 = probe.load(DATA / "examples" / "02-gemm-v6")
    assert [(p.name, p.role) for p in v6.phases].count(("mma", "math1")) == 1
    assert [(p.name, p.role) for p in v6.phases].count(("mma", "math2")) == 1
    assert [w.line for w in v6.async_ops[0].wait] == [216, 239]
    assert v6.async_ops[0].slot == "s"

    moe = probe.load(DATA / "examples" / "03-megamoe")
    assert len(moe.sources) == 2 and len(moe.phases) == 11 and len(moe.async_ops) == 2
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
VIOLATIONS = [
    ("unknown key", _set(["roles"], {"math1": "4-7"}), "/roles", FIX),
    ("python field name instead of key", _set(["async_ops"], []), "/async_ops", FIX),
    ("no kernel", _drop("kernel"), "/kernel", FIX),
    ("kernel with template", _set(["kernel"], "kernel<int>"), "/kernel", FIX),
    ("negative launch", _set(["launch"], -1), "/launch", FIX),
    ("lines reversed", _set(["phases", 0, "lines"], [9, 3]), "/phases/0/lines", FIX),
    ("empty role", _set(["phases", 0, "role"], ""), "/phases/0/role", FIX),
    ("line zero", _set(["async", 0, "issue", "line"], 0), "/async/0/issue/line", FIX),
    ("no wait point", _set(["async", 0, "wait"], []), "/async/0/wait", FIX),
    ("short hash", _set(["sources", V6_FILE], "sha256:3071ce"), f"/sources/{V6_FILE}", FIX),
    ("path leaves source dir", _set(["sources"], {"../x.cu": V6["sources"][V6_FILE]}),
     "/sources", FIX),
    ("nothing to probe", _drop("phases", "async"), "", FIX),
    ("same async name twice", _set(["async"], V6["async"] * 2), "/async/1/name", FIX),
    ("same name and role twice", _set(["phases", 4, "role"], "math1"), "/phases/4", ROLE),
    ("phase file not in sources", _set(["phases", 0, "file"], "other.cu"), "/phases/0/file", ADD),
    ("wait file not in sources", _set(["async", 0, "wait", 1, "file"], "other.cu"),
     "/async/0/wait/1/file", ADD),
]


@pytest.mark.parametrize(
    ("mutate", "where", "action"),
    [case[1:] for case in VIOLATIONS],
    ids=[case[0] for case in VIOLATIONS],
)
def test_violation_is_reported_at_its_field(write_input, mutate, where, action):
    doc = copy.deepcopy(V6)
    mutate(doc)
    with pytest.raises(Rejected) as rejected:
        probe.load(write_input("probe.json", doc))
    problems = rejected.value.problems
    assert [(p.where, p.action) for p in problems] == [(f"probe.json:{where}", action)]
    assert problems[0].check is Check.INPUT and problems[0].who == "agent"
    assert rejected.value.next == "Fix probe.json and call again."


def test_add_source_says_which_file(write_input):
    doc = copy.deepcopy(V6)
    doc["phases"][0]["file"] = "other.cu"
    with pytest.raises(Rejected) as rejected:
        probe.load(write_input("probe.json", doc))
    assert rejected.value.problems[0].to == {"file": "other.cu"}


def test_every_violation_is_reported_at_once(write_input):
    doc = copy.deepcopy(V6)
    doc["phases"][0]["lines"] = [9, 3]
    doc["extra"] = 1
    with pytest.raises(Rejected) as rejected:
        probe.load(write_input("probe.json", doc))
    assert len(rejected.value.problems) == 2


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
def test_a_file_that_cannot_be_read_is_a_problem_not_a_crash(tmp_path, kind):
    _unreadable(tmp_path, kind)
    if kind == "no permission" and os.access(tmp_path / "probe.json", os.R_OK):
        pytest.skip("running as a user that ignores file permissions")
    with pytest.raises(Rejected) as rejected:
        probe.load(tmp_path)
    (problem,) = rejected.value.problems
    assert (problem.where, problem.action) == ("probe.json:", Action.FIX_INPUT)


@pytest.mark.parametrize("example", ["01-gemm-v1", "02-gemm-v6"])
def test_example_hashes_match_the_kernels_in_the_repository(example):
    spec = probe.load(DATA / "examples" / example)
    probe.check_sources(spec, DATA / "kernels")


def _spec_for(tmp_path, name: str, content: bytes):
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    return probe.ProbeSpec.model_validate(
        {"kernel": "k", "sources": {name: digest},
         "phases": [{"name": "p", "file": name, "lines": [1, 1]}]}
    )


def test_source_hashes_match(tmp_path):
    spec = _spec_for(tmp_path, "sub/k.cu", b"void k() {}\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "k.cu").write_bytes(b"void k() {}\n")
    probe.check_sources(spec, tmp_path)


def test_source_changed_reports_facts_and_suggests_no_repair(tmp_path):
    spec = _spec_for(tmp_path, "sub/k.cu", b"void k() {}\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "k.cu").write_bytes(b"void k() { }\n")
    with pytest.raises(Rejected) as rejected:
        probe.check_sources(spec, tmp_path)
    (problem,) = rejected.value.problems
    assert problem.where == "probe.json:/sources/sub~1k.cu"
    assert problem.action is Action.NONE and problem.to is None and problem.why is None
    assert problem.measured["expected"] == spec.sources["sub/k.cu"]
    assert problem.measured["actual"] != problem.measured["expected"]
    assert rejected.value.next.startswith("Do not edit the hashes")


def test_source_missing(tmp_path):
    spec = _spec_for(tmp_path, "k.cu", b"")
    with pytest.raises(Rejected) as rejected:
        probe.check_sources(spec, tmp_path)
    assert "not found" in rejected.value.problems[0].what
