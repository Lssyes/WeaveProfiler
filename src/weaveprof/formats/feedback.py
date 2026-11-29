"""feedback.json: what went wrong, where, and whose move it is (UI 4.3).

Responsible for: the shape of one problem; the exception every step raises
when it cannot continue; reading an agent-written JSON file so that each
schema violation becomes a problem pointing at the offending field.
Not responsible for: deciding that something is a problem (the step that
measured it does), or writing the artifact directory (pipeline).
"""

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
    where: str | None = None  # "<file>:<JSON pointer>", e.g. "probe.json:/phases/3/lines"
    why: str | None = None  # only when the engine is certain of the cause
    action: Action
    to: dict[str, Any] | None = None  # the suggested new value, when there is one
    who: Who


class Feedback(Strict):
    """The whole of feedback.json. Written whenever `code` is 1 or 2."""

    schema_: Literal[1] = Field(default=1, alias="schema")
    code: ExitCode
    problems: tuple[Problem, ...]
    next: str  # one sentence: what to do before calling again


class Rejected(Exception):
    """Raised by a step that cannot continue; carries the problems to report."""

    def __init__(self, problems: Sequence[Problem]) -> None:
        super().__init__("; ".join(problem.what for problem in problems))
        self.problems = tuple(problems)


def pointer(*parts: str | int) -> str:
    """JSON pointer (RFC 6901) to a field, e.g. pointer("phases", 3) -> "/phases/3"."""
    escaped = (str(part).replace("~", "~0").replace("/", "~1") for part in parts)
    return "".join(f"/{part}" for part in escaped)


def read_input(model: type[Model], path: Path) -> Model:
    """Load one JSON file written by the agent; raise Rejected on any violation.

    A missing file, malformed JSON, an unknown key and a wrong type are all
    reported the same way: one problem each, with `where` naming the field.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise Rejected([_input_problem(f"{path.name} not found", f"{path.name}:")]) from None
    try:
        return model.model_validate_json(text)
    except ValidationError as error:
        problems = [
            _input_problem(item["msg"], f"{path.name}:{pointer(*item['loc'])}")
            for item in error.errors()
        ]
        raise Rejected(problems) from None


def _input_problem(what: str, where: str) -> Problem:
    return Problem(check=Check.INPUT, what=what, where=where, action=Action.NONE, who="agent")
