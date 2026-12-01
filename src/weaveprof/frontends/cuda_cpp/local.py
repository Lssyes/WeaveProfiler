"""Where probes go, as far as one function can tell (UI 2.4, rules 1 to 8 and 10).

Responsible for: checking each location of probe.json against the syntax
tree: a region covers whole statements of one block; an issue or wait point
is the statement that starts on its line; the code can be read by the
parser; a region that is entered is also left; regions nest but do not cross.
For each legal location, the probe sites it needs.
Not responsible for: anything between functions: the kernel entry, scope
objects, call sites (scope); writing the instrumented text (write).

A location that breaks a rule is never repaired. It is rejected, with the
nearest range of whole statements as a suggestion when there is one.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tree_sitter import Node

from weaveprof.formats.feedback import Problem, Rejected, pointer
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import Mark, ProbeSite, SiteKind
from weaveprof.frontends.cuda_cpp.tree import (
    LOOPS,
    MACROS,
    Source,
    Span,
    block_around,
    first_error,
    lost_structure,
    parse,
    stray_conditional,
    touched,
)


class _Illegal(Exception):
    """A declared location that breaks a rule. Becomes one problem."""

    def __init__(self, what: str, to: dict[str, Any] | None = None, **measured: Any) -> None:
        super().__init__(what)
        self.what, self.to, self.measured = what, to, measured

    def problem(self, where: str, place: str) -> Problem:
        return Problem(
            check=Check.INPUT,
            what=f"{place}: {self.what}",
            measured=self.measured,
            where=f"probe.json:{where}",
            action=Action.MOVE,
            to=self.to,
            who="agent",
        )


@dataclass(frozen=True)
class _Spot:
    """A declared location, resolved to whole statements of one block."""

    source: Source
    block: Node
    statements: tuple[Node, ...]

    @property
    def lines(self) -> tuple[int, int]:
        first, last = self.statements[0], self.statements[-1]
        return self.source.lines(first)[0], self.source.lines(last)[1]


@dataclass
class _Draft:
    marks: list[Mark] = field(default_factory=list)
    slot: str | None = None
    loops: tuple[tuple[int, int], ...] = ()


class _Sites:
    """Probe sites in the order they were first needed. One site per place:
    declarations that share a place share its probe (UI 2.5)."""

    def __init__(self) -> None:
        self._drafts: dict[tuple[str, int, bool], _Draft] = {}

    def add(self, file: str, spot: _Spot, before: bool, mark: Mark, slot: str | None) -> None:
        source = spot.source
        line = source.lifted(spot.lines[0]) if before else spot.lines[1]
        reason = source.cannot_insert_before(line if before else line + 1)
        if reason is not None:
            side = "before" if before else "after"
            raise _Illegal(f"a probe cannot be put {side} line {line}: {reason}")
        draft = self._drafts.setdefault((file, line, before), _Draft(loops=_loops(spot)))
        if slot is not None and draft.slot not in (None, slot):
            raise _Illegal(
                "two async operations share this probe but name different slots",
                slots=[draft.slot, slot],
            )
        draft.slot = draft.slot or slot
        draft.marks.append(mark)

    def numbered(self) -> tuple[ProbeSite, ...]:
        return tuple(
            ProbeSite(number, file, line, before, tuple(draft.marks), draft.slot, draft.loops)
            for number, ((file, line, before), draft) in enumerate(self._drafts.items(), start=1)
        )


def place(probe: ProbeSpec, source_dir: Path) -> tuple[ProbeSite, ...]:
    """Check every location of probe.json and return the probe sites they need.

    The same input always gives the same sites with the same ids. Raises
    Rejected listing every location that breaks a rule.
    """
    sources = {name: parse((source_dir / name).read_bytes()) for name in probe.sources}
    sites = _Sites()
    problems = _place_regions(probe, sources, sites) + _place_async(probe, sources, sites)
    if problems:
        raise Rejected(problems, next="Move the listed locations in probe.json and call again.")
    return sites.numbered()


def _place_regions(probe: ProbeSpec, sources: dict[str, Source], sites: _Sites) -> list[Problem]:
    problems = []
    placed: list[tuple[str, tuple[int, int]]] = []
    for index, region in enumerate(probe.regions):
        source, (first, last) = sources[region.file], region.lines
        ref = pointer("regions", index)
        try:
            spot = _range(source, first, last)
            _check(spot, must_leave_at_end=True)
            for file, other in placed:
                if file == region.file and _cross(other, spot.lines):
                    raise _Illegal("this region and another one cross", other=list(other))
            begin = Mark(SiteKind.REGION_BEGIN, ref, _echo(spot, before=True))
            end = Mark(SiteKind.REGION_END, ref, _echo(spot, before=False))
            sites.add(region.file, spot, True, begin, None)
            sites.add(region.file, spot, False, end, None)
            placed.append((region.file, spot.lines))
        except _Illegal as illegal:
            problems.append(illegal.problem(f"{ref}/lines", f"{region.file}:{first}-{last}"))
    return problems


def _place_async(probe: ProbeSpec, sources: dict[str, Source], sites: _Sites) -> list[Problem]:
    problems = []
    for index, op in enumerate(probe.async_ops):
        points = [("issue", op.issue)] + [(f"wait/{j}", wait) for j, wait in enumerate(op.wait)]
        for part, point in points:
            source, ref = sources[point.file], f"{pointer('async', index)}/{part}"
            try:
                spot = _point(source, point.line)
                _check(spot, must_leave_at_end=part != "issue")
                if part == "issue":
                    issue = Mark(SiteKind.ISSUE, ref, _echo(spot, before=True))
                    sites.add(point.file, spot, True, issue, op.slot)
                else:
                    begin = Mark(SiteKind.WAIT_BEGIN, ref, _echo(spot, before=True))
                    end = Mark(SiteKind.WAIT_END, ref, _echo(spot, before=False))
                    sites.add(point.file, spot, True, begin, op.slot)
                    sites.add(point.file, spot, False, end, op.slot)
            except _Illegal as illegal:
                problems.append(illegal.problem(f"{ref}/line", f"{point.file}:{point.line}"))
    return problems


def _echo(spot: _Spot, before: bool) -> str:
    """The source text of the line a probe goes in front of, or after: what the
    agent checks its declaration against. In front of a statement this can be
    a prefix line above it, such as `#pragma unroll`."""
    source = spot.source
    return source.text(source.lifted(spot.lines[0]) if before else spot.lines[1])


def _range(source: Source, first: int, last: int) -> _Spot:
    """Rule 1: the lines are consecutive whole statements of one block."""
    if last > source.line_count:
        raise _Illegal(f"the file has only {source.line_count} lines")
    span = source.span(first, last)
    if span is None and any(n in source.prefixes for n in range(first, last + 1)):
        raise _Illegal("these lines belong to the statement below them and hold nothing else")
    if span is None:
        raise _Illegal("these lines contain no code")
    block = block_around(span, source)
    found = touched(block, span, source)
    if found and all(touch.whole for touch in found):
        spot = _Spot(source, block, tuple(touch.node for touch in found))
        _ends_before_a_prefix(spot, first, last)
        return spot
    if any(touch.node.type in MACROS for touch in found):
        raise _Illegal("these lines are inside a macro definition")
    raise _Illegal(
        "these lines are not whole statements of one block", to=_widened(source, first, last)
    )


def _ends_before_a_prefix(spot: _Spot, first: int, last: int) -> None:
    """A `#pragma`, or a macro name on a line of its own, belongs to the
    statement below it: a range cannot end with one (the probe after the
    range would come between the two)."""
    source = spot.source
    trailing = [n for n in range(spot.lines[1], last + 1) if n in source.prefixes]
    if trailing:
        kept = [s for s in spot.statements if source.lines(s)[1] < trailing[0]]
        to = {"lines": [first, source.lines(kept[-1])[1]]} if kept else None
        what = f"line {trailing[0]} belongs to the statement after these lines, not to them"
        raise _Illegal(what, to=to)


def _widened(source: Source, first: int, last: int) -> dict[str, Any] | None:
    """The smallest range of whole statements that contains the given lines."""
    while True:
        span = source.span(first, last)
        block = block_around(span, source)
        found = touched(block, span, source)
        if found and all(touch.whole for touch in found):
            return {"lines": [first, last]}
        # Grow to cover every child that was cut; if what was reached is the
        # block's own brace or directive, grow to the whole block.
        grown = [source.lines(touch.node) for touch in found]
        if not all(touch.is_statement for touch in found):
            grown.append(source.lines(block))
        wider = min([first, *(a for a, _ in grown)]), max([last, *(b for _, b in grown)])
        if wider == (first, last):
            return None
        first, last = wider


def _point(source: Source, line: int) -> _Spot:
    """Rule 2: exactly one statement starts on this line, and it ends its last line."""
    if line > source.line_count:
        raise _Illegal(f"the file has only {source.line_count} lines")
    if line in source.prefixes:
        raise _Illegal(
            "this line looks like a macro that belongs to the statement below it (a pragma, "
            "an if, a for): point at that statement. If the macro is a statement of its own, "
            "a probe cannot be put after it: point at a statement next to it"
        )
    span = source.span(line, line)
    if span is None:
        raise _Illegal("this line contains no code")
    start = span.code_start
    first_byte = Span(start, start + 1, start, start + 1)
    block = block_around(first_byte, source)
    found = touched(block, first_byte, source)
    node, is_statement = found[0].node, found[0].is_statement
    if node.type in MACROS:
        raise _Illegal("this line is inside a macro definition")
    if is_statement and node.type.startswith("preproc"):
        raise _Illegal("this line is a preprocessor directive, not a statement")
    if node.type == "labeled_statement":
        raise _Illegal("this line is a label; point at a statement that is not a jump target")
    if not is_statement or node.start_byte != start:
        to = {"line": source.lines(node)[0]} if is_statement else None
        raise _Illegal("no statement starts on this line", to=to)
    rest = source.rest_of_line(node)
    is_comment = rest.startswith("//") or (rest.startswith("/*") and rest.endswith("*/"))
    if rest and (not is_comment or rest.count("*/") > 1):
        raise _Illegal("something follows the statement on the line it ends on", follows=rest)
    return _Spot(source, block, (node,))


def _check(spot: _Spot, must_leave_at_end: bool) -> None:
    """Rules 6, 8 and 10, and that the spot is inside a function at all."""
    _readable(spot)
    function = _enclosing_function(spot)
    _entered_and_left_in_order(spot, function, must_leave_at_end)


def _readable(spot: _Spot) -> None:
    """Rule 10, inside the spot: the parser read every part of it. The
    semicolon a call-like prefix line lacks is not counted: it lacks it on
    purpose."""
    for statement in spot.statements:
        error = first_error(statement)
        if statement.start_byte in spot.source.prefix_calls and error == statement.children[-1]:
            error = first_error(statement.children[0])
        if error is not None:
            line = spot.source.lines(error)[0]
            raise _Illegal("the parser cannot read part of these lines", line=line)


def _enclosing_function(spot: _Spot) -> Node:
    """Rules 6 and 10, around the spot: it is in a function whose braces and
    `#if` nesting the parser followed, and can reach that function's recorder."""
    source, above = spot.source, _ancestors(spot.block)
    # The function is the outermost definition around the spot: a macro
    # followed by a braced block reads as a function definition of its own.
    functions = [i for i, node in enumerate(above) if node.type == "function_definition"]
    if not functions:
        raise _Illegal("these lines are not inside a function body")
    function = above[functions[-1]]
    lost = stray_conditional(function, source)
    for node in above[: functions[-1]]:
        lost = lost or (node if node.type == "ERROR" else None)
        for child in node.children:
            lost = lost or lost_structure(child)
        if node.type == "lambda_expression" and not _captures_by_reference(node, source):
            raise _Illegal(
                "these lines are in a lambda that does not capture by reference ([&])",
                line=source.lines(node)[0],
            )
        if node.type == "function_definition" and node.parent.type == "field_declaration_list":
            raise _Illegal(
                "these lines are in a member function of a local class, which cannot "
                "reach the recorder of the function around it",
                line=source.lines(node)[0],
            )
    if lost is not None:
        raise _Illegal(
            "the parser lost track of the braces or the #if nesting in this function",
            line=source.lines(lost)[0],
        )
    return function


def _entered_and_left_in_order(spot: _Spot, function: Node, must_leave_at_end: bool) -> None:
    """Rule 8 and its mirror image: nothing jumps out of the spot before its
    end, and nothing jumps into it past the probe in front of it."""
    source = spot.source
    if any(statement.type == "case_statement" for statement in spot.statements):
        raise _Illegal("a case label is jumped to by its switch, past the probe in front of it")
    jump = _jump_in(spot, function)
    if jump is not None:
        raise _Illegal(
            "a goto outside these lines jumps into them, past the probe in front of them",
            line=source.lines(jump)[0],
        )
    jump = _jump_out(spot.statements, source) if must_leave_at_end else None
    if jump is not None:
        raise _Illegal(
            "a statement here jumps out before the last line is reached",
            line=source.lines(jump)[0],
            statement=source.text(source.lines(jump)[0]),
        )


def _jump_in(spot: _Spot, function: Node) -> Node | None:
    """A goto elsewhere in the function to a label inside the spot."""
    labels = {
        node.child_by_field_name("label").text
        for node, _, _ in _descend(spot.statements)
        if node.type == "labeled_statement"
    }
    if not labels:
        return None
    first, last = spot.statements[0].start_byte, spot.statements[-1].end_byte
    for node, _, _ in _descend((function,)):
        is_outside = not first <= node.start_byte < last
        if node.type == "goto_statement" and is_outside:
            if node.child_by_field_name("label").text in labels:
                return node
    return None


def _ancestors(node: Node) -> list[Node]:
    """The node, then each node around it, innermost first."""
    found = []
    while node is not None:
        found.append(node)
        node = node.parent
    return found


def _captures_by_reference(lambda_: Node, source: Source) -> bool:
    """Rule 6: only a `[&]` lambda can reach the recorder state of its function."""
    captures = lambda_.child_by_field_name("captures")
    return captures is not None and any(
        child.type == "lambda_default_capture" and child.text == b"&" for child in captures.children
    )


def _jump_out(statements: tuple[Node, ...], source: Source) -> Node | None:
    """Rule 8: a return, break, continue or goto that leaves these statements."""
    inside = list(_descend(statements))
    labels = {
        node.child_by_field_name("label").text
        for node, _, _ in inside
        if node.type == "labeled_statement"
    }
    for node, in_loop, in_switch in inside:
        kind = node.type
        if (
            kind in ("return_statement", "co_return_statement")
            or (kind == "break_statement" and not (in_loop or in_switch))
            or (kind == "continue_statement" and not in_loop)
            or (kind == "goto_statement" and node.child_by_field_name("label").text not in labels)
        ):
            return node
    return None


def _descend(statements: tuple[Node, ...]):
    """Every node under these statements, with whether a loop or a switch that is
    also under them encloses it. Nested lambdas are skipped: they return on their own."""
    stack = [(statement, False, False) for statement in reversed(statements)]
    while stack:
        node, in_loop, in_switch = stack.pop()
        if node.type == "lambda_expression":
            continue
        yield node, in_loop, in_switch
        in_loop = in_loop or node.type in LOOPS
        in_switch = in_switch or node.type == "switch_statement"
        stack.extend((child, in_loop, in_switch) for child in reversed(node.children))


def _cross(one: tuple[int, int], other: tuple[int, int]) -> bool:
    """Rule 7: two ranges overlap without one containing the other."""
    (a, b), (c, d) = sorted([one, other])
    return a < c <= b < d


def _loops(spot: _Spot) -> tuple[tuple[int, int], ...]:
    """Line ranges of the loops around this spot, innermost first, within its function."""
    found = []
    node = spot.block
    while node is not None and node.type != "lambda_expression":
        if node.type in LOOPS:
            found.append(spot.source.lines(node))
        node = node.parent
    return tuple(found)
