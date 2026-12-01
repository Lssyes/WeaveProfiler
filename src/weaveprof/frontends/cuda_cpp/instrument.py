"""The text of the instrumented copy (UI 1.5, Spec 4.1 item 1).

Responsible for: turning a plan into the bytes of each file it touches: the
recorder's text near the top, the recorder's macros at the planned lines,
and every other byte as it was.
Not responsible for: where anything goes (local, scope); what the macros do
(recorders); the files of the copy that nothing is put into (the runner
copies those).

What goes where, all from the plan:

    in front of a line   the scope object, then the probe, then the save of a
                         wrapped call (WP_OUT)
    after a line         the restore of a wrapped call (WP_IN), then the probe

"After line 9" comes before "in front of line 10", because line 9 does.
Inserted lines take the line ending of the line they are put next to, and
its indentation; WP_IN takes that of the call it follows, which may span
lines. A probe's comment names the declarations it records for.
"""

import re
from collections import defaultdict

from weaveprof.frontends.base import InjectionPlan, ProbeSite

END = 0x8000_0000  # set in the id of a probe that ends something
LAST_ID = 0x07FF_FFFF  # the bits above belong to the recorder's own tags

_BOM = b"\xef\xbb\xbf"
_PRAGMA_ONCE = re.compile(rb"#\s*pragma\s+once\b")
_IFNDEF = re.compile(rb"#\s*ifndef\s+(\w+)")


def files(plan: InjectionPlan, recorder: str) -> dict[str, bytes]:
    """Every file the plan puts something into, as it is to be written."""
    found = {}
    for name, raw in plan.originals.items():
        sites = [site for site in plan.sites if site.file == name]
        scopes = [scope for scope in plan.scopes if scope.file == name]
        # line -> (order on that line, text, line whose indentation it takes)
        before: dict[int, list[tuple[int, bytes, int]]] = defaultdict(list)
        after: dict[int, list[tuple[int, bytes, int]]] = defaultdict(list)
        for scope in scopes:
            kind = b"WP_KERNEL_SCOPE();" if scope.is_kernel_entry else b"WP_SCOPE();"
            before[scope.line].append((0, kind, scope.line))
            for first, last in scope.call_sites:
                before[first].append((2, b"WP_OUT();", first))
                after[last].append((0, b"WP_IN();", first))
        for site in sites:
            (before if site.before else after)[site.line].append((1, _probe(site), site.line))
        found[name] = _file(raw, before, after, recorder.encode())
    return found


def _probe(site: ProbeSite) -> bytes:
    if not 1 <= site.id <= LAST_ID:
        raise ValueError(f"probe id {site.id} is outside 1..{LAST_ID:#x}")
    tag = f"{site.id | END:#x}" if not site.before else str(site.id)
    # In parentheses: a comma in the expression (`f<int, 2>()`) would split the macro's arguments.
    call = f"WP_REC_SLOT({tag}, ({site.slot}));" if site.slot else f"WP_REC({tag});"
    what = ", ".join(f"{mark.ref} {mark.kind.value}" for mark in site.marks)
    return f"{call}  // {what}".encode()


def _file(
    raw: bytes,
    before: dict[int, list[tuple[int, bytes, int]]],
    after: dict[int, list[tuple[int, bytes, int]]],
    recorder: bytes,
) -> bytes:
    bom = _BOM if raw.startswith(_BOM) else b""  # the recorder goes after it, not before
    lines = raw[len(bom) :].split(b"\n")
    indents = [line[: len(line) - len(line.lstrip(b" \t"))] for line in lines]
    crlf = lines[0].endswith(b"\r")
    block = recorder.rstrip(b"\n").replace(b"\n", b"\r\n" if crlf else b"\n")
    top = _top(lines)
    out = []
    for number, line in enumerate(lines, start=1):
        if number == top:
            out.append(block + (b"\r" if crlf else b""))
        end = b"\r" if line.endswith(b"\r") else b""
        for _, text, indent_from in sorted(before[number], key=lambda item: item[0]):
            out.append(indents[indent_from - 1] + text + end)
        out.append(line)
        for _, text, indent_from in sorted(after[number], key=lambda item: item[0]):
            out.append(indents[indent_from - 1] + text + end)
    if top > len(lines):
        out.append(block)
    return bom + b"\n".join(out)


def _top(lines: list[bytes]) -> int:
    """The line the recorder's text goes in front of: below `#pragma once`, or
    below the `#define` of an include guard, if the file opens with one;
    otherwise the first line. Comments and blank lines before it are skipped."""
    code: list[tuple[int, bytes]] = []
    in_comment = False
    for number, line in enumerate(lines, start=1):
        text = line.strip()
        if in_comment:
            in_comment = b"*/" not in text
            continue
        if not text or text.startswith(b"//"):
            continue
        if text.startswith(b"/*"):
            in_comment = b"*/" not in text[2:]
            continue
        code.append((number, text))
        if len(code) == 2:
            break
    if code and _PRAGMA_ONCE.match(code[0][1]):
        return code[0][0] + 1
    guard = _IFNDEF.match(code[0][1]) if code else None
    if guard and len(code) == 2:
        if re.match(rb"#\s*define\s+" + re.escape(guard.group(1)) + rb"\b", code[1][1]):
            return code[1][0] + 1
    return 1
