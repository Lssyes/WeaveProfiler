"""The structure rules of the package, checked on the source text.

1. A module imports only from layers below its own.
2. Capability modules do not import each other.
3. Capability and orchestration modules name no device, vendor or frontend.
"""

import ast
import re
from pathlib import Path

import pytest

import weaveprof

ROOT = Path(weaveprof.__file__).parent

DESCRIPTIONS = {"formats", "model", "frontends", "platforms"}
CAPABILITIES = {"inject", "runner", "capture", "decode", "checks", "render", "export", "seal"}
ORCHESTRATION = {"pipeline", "doctor"}
ACCESS = {"cli", "mcp_server", "install", "hooks"}

SPECIFIC_NAMES = re.compile(r"cuda|nvidia|nvcc|nsys|h20|tree.?sitter", re.IGNORECASE)


def _imported(path: Path) -> set[str]:
    """Top-level weaveprof modules that the file at `path` imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] == "weaveprof":
                found.update(parts[1:2] or [alias.name for alias in node.names])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "weaveprof":
                    found.update(parts[1:2])
    return found


def _files(layer: set[str]) -> list[Path]:
    files = []
    for name in sorted(layer):
        single = ROOT / f"{name}.py"
        files += [single] if single.exists() else sorted((ROOT / name).glob("*.py"))
    return files


def test_every_module_belongs_to_a_layer():
    present = {path.stem for path in ROOT.iterdir() if not path.name.startswith("_")}
    in_kernel = {"recorders", "runonce"}
    assert present == DESCRIPTIONS | CAPABILITIES | ORCHESTRATION | ACCESS | in_kernel


@pytest.mark.parametrize("path", _files(DESCRIPTIONS), ids=lambda p: str(p.relative_to(ROOT)))
def test_descriptions_import_only_descriptions(path):
    assert _imported(path) <= DESCRIPTIONS


@pytest.mark.parametrize("path", _files(CAPABILITIES), ids=lambda p: p.stem)
def test_capabilities_do_not_import_each_other(path):
    assert _imported(path) <= DESCRIPTIONS


@pytest.mark.parametrize("path", _files(ORCHESTRATION), ids=lambda p: p.stem)
def test_orchestration_does_not_import_access(path):
    assert _imported(path) <= DESCRIPTIONS | CAPABILITIES


@pytest.mark.parametrize(
    "path", _files(CAPABILITIES | ORCHESTRATION | {"model"}), ids=lambda p: p.stem
)
def test_no_device_or_frontend_names_above_the_descriptions(path):
    assert SPECIFIC_NAMES.findall(path.read_text()) == []


def test_helper_library_uses_only_the_standard_library():
    assert _imported(ROOT / "runonce" / "__init__.py") == set()
