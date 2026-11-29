"""Base class shared by the file-format models."""

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    """A JSON object: unknown keys are errors, fields cannot be reassigned.

    Unknown keys are rejected so that a misspelt field is reported instead of
    being silently ignored. A few keys are not valid Python names ("async",
    "pass", "schema"); those fields have another name in Python and the key
    as their alias. Code may use either. A file may only use the key: files
    are parsed with `by_name=False` (see feedback.read_input).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)
