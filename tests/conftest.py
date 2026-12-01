"""Shared helpers for the tests."""

import json
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
EXAMPLES = sorted((DATA / "examples").iterdir())


@pytest.fixture(params=EXAMPLES, ids=lambda path: path.name)
def example_dir(request) -> Path:
    """Each of the three example input directories in turn."""
    return request.param


@pytest.fixture
def write_input(tmp_path):
    """Write a dict as `<tmp>/<name>` and return the directory."""

    def write(name: str, content: dict) -> Path:
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
        return tmp_path

    return write
