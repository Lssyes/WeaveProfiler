"""feedback.json: what went wrong, where, and whose move it is (UI 4.3).

Responsible for: the shape of one problem; the exception every step raises
when it cannot continue; reading an agent-written JSON file so that each
violation becomes a problem pointing at the offending field.
Not responsible for: deciding that something is a problem (the step that
measured it does), or writing the artifact directory (pipeline).
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import Field, ValidationError

from weaveprof.formats._base import Strict
from weaveprof.formats.vocab import Action, Check, ExitCode, Who

Model = TypeVar("Model", bound=Strict)


class Problem(Strict):
    """One problem. The only shape in which any step reports a failure."""

    check: Check
    what: str  # one sentence stating the fact
    measured: dict[str, Any] = {}  # the numbers behind `what`
    where: str | None = None  # "<file>:<JSON pointer>", e.g. "probe.json:/regions/3/lines"
    why: str | None = None  # the cause, only when the engine is certain of it
    action: Action
    to: dict[str, Any] | None = None  # the suggested new value, when there is one
    who: Who


class Feedback(Strict):
    """The whole of feedback.json. Written whenever `code` is 1 or 2; also when a call
    masked a secret value in what it keeps, as a reminder, whatever the code."""

    schema_: Literal[1] = Field(default=1, alias="schema")
    code: ExitCode
    problems: tuple[Problem, ...] = Field(min_length=1)  # a failure names what failed
    next: str  # one sentence: what to do before calling again


class Rejected(Exception):
    """Raised by a step that cannot continue.

    Carries at least one problem, and the `next` sentence of feedback.json:
    the step that found the problems is the one that knows what to do about
    them.
    """

    def __init__(self, problems: Sequence[Problem], next: str) -> None:
        if not problems:
            raise ValueError("a step that rejects its input must say what is wrong with it")
        super().__init__("; ".join(problem.what for problem in problems))
        self.problems = tuple(problems)
        self.next = next


def pointer(*parts: str | int) -> str:
    """JSON pointer (RFC 6901) to a field, e.g. pointer("regions", 3) -> "/regions/3"."""
    escaped = (str(part).replace("~", "~0").replace("/", "~1") for part in parts)
    return "".join(f"/{part}" for part in escaped)


def read_json(path: Path) -> Any:
    """Parse one JSON file written by the agent.

    Raises Rejected when the file cannot be read or is not JSON: nothing in
    it can be checked then, so this one problem is all there is to report.
    """
    try:
        return json.loads(path.read_bytes())
    except OSError as error:
        what = f"cannot read {path.name}: {error.strerror}"
    except ValueError as error:
        what = f"{path.name} is not valid JSON: {error}"
    raise Rejected([_input_problem(what, f"{path.name}:")], next=f"Fix {path.name} and call again.")


def validate(model: type[Model], document: Any, name: str) -> tuple[Model | None, list[Problem]]:
    """Check a parsed file against its format: the model, or one problem per violation.

    An unknown key and a wrong type are reported the same way, with `where`
    naming the field. Only the keys of the file format are accepted, not the
    Python names of the fields behind them.
    """
    try:
        return model.model_validate(document, by_name=False), []
    except ValidationError as error:
        found = error.errors()
        return None, [_input_problem(e["msg"], f"{name}:{pointer(*e['loc'])}") for e in found]


def read_input(model: type[Model], path: Path) -> Model:
    """Load one JSON file written by the agent; raise Rejected listing every violation."""
    loaded, problems = validate(model, read_json(path), path.name)
    if loaded is None:
        raise Rejected(problems, next=f"Fix {path.name} and call again.")
    return loaded


def _input_problem(what: str, where: str) -> Problem:
    return Problem(check=Check.INPUT, what=what, where=where, action=Action.FIX_INPUT, who="agent")
