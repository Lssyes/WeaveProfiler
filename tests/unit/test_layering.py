"""Two of the three structure rules of Spec 9, checked on the source text.

- Capability modules do not call each other: a module imports only from
  layers below its own, and capability modules do not import each other.
- Capability and orchestration modules name no device, vendor or frontend.

The third rule, one implementation per concept, cannot be checked by a
test; it is a matter for review.
"""

import ast
import re
import sys
from pathlib import Path

import pytest

import weaveprof

ROOT = Path(weaveprof.__file__).parent

DESCRIPTIONS = {"formats", "model", "frontends", "platforms"}
CAPABILITIES = {"inject", "runner", "capture", "decode", "checks", "export", "seal"}
ORCHESTRATION = {"pipeline", "doctor"}
ACCESS = {"cli", "mcp_server", "install", "hooks"}
IN_KERNEL = {"recorders", "runonce"}

# Names of devices, vendors, vendor tools and kernel languages: the ones in
# use now and the ones on the roadmap (Spec 4.2). Short ones match as words.
SPECIFIC_NAMES = re.compile(
    r"cuda|cupti|cuobjdump|nvidia|nvcc|nvdisasm|nsys|h20|b300|sm_90|hgmma|qgmma|tree.?sitter"
    r"|triton|cutedsl|rocm|rocprof|mi308|\b(amd|hip|ptx|sass)\b",
    re.IGNORECASE,
)


def _imported(path: Path) -> set[str]:
    """Top-level weaveprof modules that the file at `path` imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            # A relative import would hide the module name from this test.
            assert node.level == 0, f"relative import in {path}"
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
        files += [single] if single.exists() else sorted((ROOT / name).rglob("*.py"))
    return files


def test_every_module_belongs_to_a_layer():
    present = {path.stem for path in ROOT.iterdir() if not path.name.startswith("_")}
    assert present == DESCRIPTIONS | CAPABILITIES | ORCHESTRATION | ACCESS | IN_KERNEL


@pytest.mark.parametrize("path", _files(DESCRIPTIONS), ids=lambda p: str(p.relative_to(ROOT)))
def test_descriptions_import_only_descriptions_and_the_layer_below(path):
    assert _imported(path) <= DESCRIPTIONS | IN_KERNEL


@pytest.mark.parametrize("path", _files(CAPABILITIES), ids=lambda p: p.stem)
def test_capabilities_do_not_import_each_other(path):
    own_package = path.relative_to(ROOT).parts[0]
    assert _imported(path) - {own_package} <= DESCRIPTIONS


@pytest.mark.parametrize("path", _files(ORCHESTRATION), ids=lambda p: p.stem)
def test_orchestration_does_not_import_access(path):
    assert _imported(path) <= DESCRIPTIONS | CAPABILITIES


@pytest.mark.parametrize(
    "path", _files(CAPABILITIES | ORCHESTRATION | {"model"}), ids=lambda p: p.stem
)
def test_no_device_or_frontend_names_above_the_descriptions(path):
    assert SPECIFIC_NAMES.findall(path.read_text()) == []


@pytest.mark.parametrize(
    "path", _files(IN_KERNEL), ids=lambda p: str(p.relative_to(ROOT))
)
def test_in_kernel_layer_imports_nothing_of_weaveprof(path):
    """The lowest layer: nothing below it to take from."""
    assert _imported(path) == set()


def test_helper_library_uses_only_the_standard_library():
    tree = ast.parse((ROOT / "runonce" / "__init__.py").read_text())
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            modules.add(node.module.split(".")[0])
        elif isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
    assert modules <= sys.stdlib_module_names
