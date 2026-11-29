"""Base class shared by the file-format models."""

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    """A JSON object: unknown keys are errors, values never change after loading.

    Unknown keys are rejected so that a misspelt field is reported instead of
    being silently ignored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)
