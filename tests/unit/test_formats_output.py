"""The files the engine writes: feedback.json, the result line, summary.json."""

import json

import pytest
from pydantic import ValidationError

from tests.conftest import DATA
from weaveprof.formats.feedback import Feedback, Problem, Rejected, pointer
from weaveprof.formats.result import ProfileResult
from weaveprof.formats.summary import Summary
from weaveprof.formats.vocab import Action, Check, ExitCode


def _round_trip(model, name):
    text = (DATA / name).read_text()
    original = json.loads(text)
    loaded = model.model_validate_json(text, by_name=False)
    assert json.loads(loaded.model_dump_json(by_alias=True, exclude_unset=True)) == original
    return loaded


def test_pointer_escapes_slashes_in_keys():
    assert pointer() == ""
    assert pointer("regions", 3, "lines") == "/regions/3/lines"
    assert pointer("sources", "a/b~c.cuh") == "/sources/a~1b~0c.cuh"


def test_feedback_round_trip():
    feedback = _round_trip(Feedback, "feedback.json")
    assert feedback.code is ExitCode.AGENT_CAN_FIX
    assert feedback.problems[0].action is Action.ADD_SOURCE
    assert feedback.problems[0].check is Check.INPUT


def test_problem_rejects_words_outside_the_vocabulary():
    fields = {"check": "input", "what": "x", "action": "fix_input", "who": "agent"}
    Problem.model_validate(fields)
    for key, value in [("action", "shrink_input"), ("check", "style"), ("who", "tool")]:
        with pytest.raises(ValidationError):
            Problem.model_validate({**fields, key: value})


def test_result_is_one_line_of_json():
    result = ProfileResult(
        code=ExitCode.AGENT_CAN_FIX, who="agent", host="gpu-box", out="/runs/k-1",
        failed=(Check.INPUT,), flagged=0, read="feedback.json",
        files={"summary.json": 9100, "feedback.json": 1400},
    )
    line = result.line()
    assert "\n" not in line
    assert json.loads(line) == {
        "code": 1, "who": "agent", "host": "gpu-box", "out": "/runs/k-1",
        "failed": ["input"], "flagged": 0, "read": "feedback.json",
        "files": {"summary.json": 9100, "feedback.json": 1400}, "error": None,
    }


def test_result_of_an_engine_failure_carries_the_message():
    result = ProfileResult(
        code=ExitCode.INTERNAL, who=None, host="gpu-box", out=None, failed=(), flagged=0,
        read=None, files={}, error="RuntimeError: disk on fire",
    )
    assert json.loads(result.line())["error"] == "RuntimeError: disk on fire"
    assert json.loads(result.line())["out"] is None


def test_files_use_the_keys_of_the_format_not_python_names():
    doc = json.loads((DATA / "feedback.json").read_text())
    doc["schema_"] = doc.pop("schema")
    with pytest.raises(ValidationError):
        Feedback.model_validate_json(json.dumps(doc), by_name=False)


def test_summary_has_no_shape_beyond_what_is_produced_today():
    assert Summary.model_validate({"schema": 1, "code": 0}).code is ExitCode.PASS
    with pytest.raises(ValidationError):
        Summary.model_validate({"schema": 1, "code": 0, "verdict": "fast"})


def test_a_failure_must_name_at_least_one_problem():
    doc = json.loads((DATA / "feedback.json").read_text())
    doc["problems"] = []
    with pytest.raises(ValidationError):
        Feedback.model_validate(doc)
    with pytest.raises(ValueError, match="must say what is wrong"):
        Rejected([], next="Fix it.")
