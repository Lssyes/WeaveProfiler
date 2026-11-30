"""Every "Spec N" and "UI N" in the code names a section that exists in docs/."""

import re
from pathlib import Path

import weaveprof

CODE = Path(weaveprof.__file__).parent
DOCS = {"Spec": "spec.md", "UI": "ui.md"}
REFERENCE = re.compile(r"\b(Spec|UI) (\d+(?:\.\d+)?)")
HEADING = re.compile(r"^#{2,3} (\d+(?:\.\d+)?)[. ]", re.MULTILINE)


def test_every_cited_section_exists():
    docs = Path(__file__).parents[2] / "docs"
    sections = {doc: set(HEADING.findall((docs / name).read_text())) for doc, name in DOCS.items()}
    cited = {
        (doc, number, str(path.relative_to(CODE)))
        for path in CODE.rglob("*.py")
        for doc, number in REFERENCE.findall(path.read_text())
    }
    assert len(cited) > 20
    assert sorted(c for c in cited if c[1] not in sections[c[0]]) == []
