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


@pytest.fixture(autouse=True)
def no_real_sudo(monkeypatch):
    """No test runs the machine's sudo, not even its listing mode: the engine's one
    sudo listing (`sudo -n -l`) answers "no rules" in every test, unless a test puts its
    own fake `sudo` on PATH and calls the real function it saved (`REAL_SUDO_LISTING`)."""
    from weaveprof.platforms import nvidia

    monkeypatch.setattr(nvidia, "_sudo_listing", lambda: (1, ""))
    monkeypatch.setattr(nvidia, "_sudo_sysctl", lambda command: (1, "", "no sudo in tests"))
    monkeypatch.setattr(nvidia, "SUDO", "/nonexistent/sudo-in-tests")  # a test's own fake, or none


@pytest.fixture(autouse=True)
def private_cache(tmp_path_factory, monkeypatch):
    """The sudo mode's off mark (capture.turn_sudo_off) goes in the caller's cache
    directory: in tests, a new one each time, never the real home's."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("cache")))


def _real_sudo_listing():
    from weaveprof.platforms import nvidia

    return nvidia._sudo_listing


def _real_sudo():
    from weaveprof.platforms import nvidia

    return nvidia.SUDO


REAL_SUDO_LISTING = _real_sudo_listing()
REAL_SUDO = _real_sudo()  # the engine's, before any test changes it


@pytest.fixture(autouse=True)
def kernel_protections(tmp_path_factory, monkeypatch):
    """The kernel's protections for sticky world-writable directories, read before sudo
    (capture.PROTECTED): on in tests, from files of the test's own (macOS has none)."""
    from weaveprof import capture

    where = tmp_path_factory.mktemp("protected")
    for name in ("protected_symlinks", "protected_regular"):
        (where / name).write_text("1\n")
    monkeypatch.setattr(
        capture, "PROTECTED", (str(where / "protected_symlinks"), str(where / "protected_regular"))
    )
