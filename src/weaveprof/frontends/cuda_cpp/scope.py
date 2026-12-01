"""What probes need between functions (UI 2.4, rules 9 and 11 to 14).

Responsible for: finding the kernel by name, or the function `entry` names;
finding the chain of functions
that leads from it to every probe, by the names of the calls, across the
files of `sources` and through functions that hold no probe themselves; for
each function on that chain, where its scope object goes and which
statements that call the next function are to be wrapped.
Not responsible for: where a probe may go inside a function (local);
writing anything (write).

Calls are matched by name alone: the tree knows no types. Every call
spelled with the name of a function on the chain is wrapped, whichever
overload it reaches; that costs a little and breaks nothing. A call made
through a pointer, a call the macro expands to, or a constructor called by
a declaration cannot be seen. If that is the only way to a probe the probe
is refused. If a visible call exists too, the unseen one is not wrapped and
nothing here notices: the callee then writes over the caller's records
without breaking their format. The recorder catches that at run time and
the records check fails (UI 2.4 rule 12; appendix 29).

Functions that are not on the chain are left alone, another kernel that
calls the same probed function included.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from tree_sitter import Node

from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.probe import FILE_NAME, FileLine, ProbeSpec
from weaveprof.formats.vocab import Action, Check
from weaveprof.frontends.base import ProbeSite, ScopeSite
from weaveprof.frontends.cuda_cpp.local import Illegal, Spot, check, point
from weaveprof.frontends.cuda_cpp.tree import BLOCKS, Source, statements

_IF_BLOCKS = ("preproc_if", "preproc_ifdef")  # an #if, #ifdef or #ifndef with its branches


@dataclass(frozen=True, eq=False)
class _Function:
    """A function defined in the sources. Compared by identity: overloads share a name."""

    name: str
    file: str
    source: Source
    node: Node
    calls: tuple[tuple[str, Node], ...]  # calls in its body to names defined in the sources
    # Calls in the arguments of a macro line hidden from the parser, as (name, line).
    hidden: tuple[tuple[str, int], ...]

    @property
    def lines(self) -> tuple[int, int]:
        return self.source.lines(self.node)

    def holds(self, site: ProbeSite) -> bool:
        return site.file == self.file and self.lines[0] <= site.line <= self.lines[1]


def scopes(
    probe: ProbeSpec, sources: dict[str, Source], sites: tuple[ProbeSite, ...]
) -> tuple[ScopeSite, ...]:
    """The scope object and the wrapped calls of every function between the
    kernel and a probe, in the order of the sources. Raises Rejected."""
    functions = _functions(sources, probe.entry)
    by_name: dict[str, list[_Function]] = {}
    for function in functions:
        by_name.setdefault(function.name, []).append(function)

    def callees(function: _Function) -> list[_Function]:
        names = [name for name, _ in function.calls] + [name for name, _ in function.hidden]
        return [callee for name in names for callee in by_name[name]]

    if probe.entry is None:
        entry = _entry(probe.kernel, by_name.get(probe.kernel, []))
    else:
        entry = _entry_at(probe.entry, functions)
    probed = [function for function in functions if any(map(function.holds, sites))]
    from_entry = _closure([entry], callees)
    # A function leads to a probe if it holds one or calls a function that does.
    leading = set(probed)
    while grown := [f for f in functions if f not in leading and leading & set(callees(f))]:
        leading.update(grown)
    chain = [function for function in functions if function in from_entry and function in leading]

    def blame(function: _Function) -> str:
        """The first declaration of probe.json that sits in or below this function."""
        below = _closure([function], callees)
        return next(s.marks[0].ref for s in sites if any(f.holds(s) for f in below))

    def blame_callee(name: str) -> str:
        return blame(next(function for function in chain if function.name == name))

    problems = _chain_problems(entry.name, sites, probed, chain, callees, blame)
    wanted = {function.name for function in chain}
    wrapped = {f: _wrapped(f, wanted, blame_callee, problems) for f in chain}
    problems += _probes_inside_calls(sites, wrapped)
    problems += _lambdas_passed_to_calls(sites, wrapped, blame_callee)
    found = []
    for function in chain if not problems else []:
        try:
            found.append(_scope(function, function is entry, sites, wrapped))
        except Illegal as illegal:
            what = f"{function.file}: {function.name}: {illegal.what}"
            problems.append(_problem(what, blame(function), Action.MOVE, **illegal.measured))
    if problems:
        raise Rejected(problems, next=f"Move the listed probes in {FILE_NAME} and call again.")
    return tuple(found)


def _functions(sources: dict[str, Source], entry: FileLine | None) -> list[_Function]:
    """Every named function with a body, in the order of the sources. What is
    nested in another function is not one: a macro followed by a braced block
    reads as a definition. A function with no plain name, such as operator(),
    is one only if it holds the line `entry` names: nothing can call it by
    name, but it can be where recording opens."""
    found: list[tuple[str, str, Source, Node]] = []
    for file, source in sources.items():
        stack = [source.root]
        while stack:
            node = stack.pop()
            if node.type != "function_definition":
                stack.extend(reversed(node.children))
                continue
            declarator = node.child_by_field_name("declarator")
            name = _name(declarator)
            if name is None and entry is not None and entry.file == file:
                first, last = source.lines(node)
                name = _spelled(declarator) if first <= entry.line <= last else None
            body = node.child_by_field_name("body")
            if name is not None and body is not None and body.type == "compound_statement":
                found.append((name, file, source, node))
    defined = {name for name, _, _, _ in found}
    functions = []
    for name, file, source, node in found:
        first, last = source.lines(node)
        hidden = tuple(
            (called, line) for line, called in source.hidden_calls
            if first <= line <= last and called in defined
        )
        functions.append(_Function(name, file, source, node, _calls(node, defined), hidden))
    return functions


def _name(node: Node | None) -> str | None:
    """The plain name a declarator or a callee ends in: no namespace, no
    template arguments, no object. None for operators and the like."""
    while node is not None:
        if node.type in ("identifier", "field_identifier"):
            return node.text.decode()
        if node.type in ("qualified_identifier", "template_function", "template_method"):
            node = node.child_by_field_name("name")
        elif node.type == "field_expression":
            node = node.child_by_field_name("field")
        else:
            node = node.child_by_field_name("declarator")
    return None


def _spelled(declarator: Node) -> str:
    """How a function with no plain name is spelled: `operator()`."""
    while declarator.child_by_field_name("declarator") is not None:
        declarator = declarator.child_by_field_name("declarator")
    return declarator.text.decode()


def _calls(function: Node, defined: set[str]) -> tuple[tuple[str, Node], ...]:
    """Calls in a function, lambdas included, to names defined in the sources."""
    found = []
    stack = [function.child_by_field_name("body")]
    while stack:
        node = stack.pop()
        if node.type == "call_expression":
            name = _name(node.child_by_field_name("function"))
            if name in defined:
                found.append((name, node))
        stack.extend(reversed(node.children))
    return tuple(found)


def _closure(
    start: Iterable[_Function], callees: Callable[[_Function], list[_Function]]
) -> set[_Function]:
    """The start functions and everything they call, directly or not."""
    found: set[_Function] = set()
    stack = list(start)
    while stack:
        function = stack.pop()
        if function not in found:
            found.add(function)
            stack.extend(callees(function))
    return found


def _entry(kernel: str, candidates: list[_Function]) -> _Function:
    """Rule 9: the one function named like the kernel."""
    if len(candidates) == 1:
        return candidates[0]
    where = f"{FILE_NAME}:/kernel"
    if not candidates:
        what = (
            f"no function named {kernel} is defined in the sources; if the kernel runs its "
            "body from elsewhere (a class's operator(), say), name that function with entry"
        )
        problem = Problem(
            check=Check.INPUT, what=what, where=where, action=Action.FIX_INPUT, who="agent"
        )
        raise Rejected([problem], next=f"Fix the kernel name or the sources in {FILE_NAME}.")
    problem = Problem(
        check=Check.INPUT,
        what=f"{kernel} is defined more than once in the sources",
        measured={"definitions": [f"{f.file}:{f.lines[0]}" for f in candidates]},
        where=where,
        action=Action.NONE,
        who="user",
    )
    raise Rejected([problem], next="Ask the user which definition is the kernel to profile.")


def _entry_at(entry: FileLine, functions: list[_Function]) -> _Function:
    """The function `entry` names: the innermost one whose definition holds the line."""
    holding = [
        f for f in functions if f.file == entry.file and f.lines[0] <= entry.line <= f.lines[1]
    ]
    if holding:
        return max(holding, key=lambda f: f.lines[0])
    problem = Problem(
        check=Check.INPUT,
        what=f"{entry.file}:{entry.line} is not inside the definition of a function",
        where=f"{FILE_NAME}:/entry/line",
        action=Action.FIX_INPUT,
        who="agent",
    )
    advice = f"Point entry in {FILE_NAME} at a line of the function where recording opens."
    raise Rejected([problem], next=advice)


def _chain_problems(
    kernel: str,
    sites: tuple[ProbeSite, ...],
    probed: list[_Function],
    chain: list[_Function],
    callees: Callable[[_Function], list[_Function]],
    blame: Callable[[_Function], str],
) -> list[Problem]:
    """Probes outside any named function, probes the kernel does not reach
    (rule 12), and recursion on the way (rule 14)."""
    problems = []
    for site in sites:
        if not any(function.holds(site) for function in probed):
            what = (
                f"{site.file}:{site.line}: this probe is not in a function with a plain name; "
                "if recording should open in that function (a class's operator() that the "
                "kernel runs, say), name it with entry"
            )
            problems.append(_problem(what, site.marks[0].ref, Action.MOVE))
    for function in probed:
        if function not in chain:
            what = (
                f"no chain of calls from {kernel} to {function.name} was found in the sources; "
                "if it passes through another file, list that file in sources"
            )
            problems.append(_problem(what, blame(function), Action.ADD_SOURCE))
    recursive = [f for f in chain if f in _closure(callees(f), callees)]
    if recursive:
        names = sorted({function.name for function in recursive})
        what = "a probe is in, or reached through, a recursive function"
        problems.append(_problem(what, blame(recursive[0]), Action.MOVE, functions=names))
    return problems


def _wrapped(
    function: _Function, wanted: set[str], blame: Callable[[str], str], problems: list[Problem]
) -> list[tuple[str, Spot]]:
    """Rule 13: the statements of `function` that call a function on the chain,
    each of which must stand on its own so that it can be wrapped."""
    found: list[tuple[str, Spot]] = []
    for name, line in function.hidden:
        if name in wanted:
            what = (
                f"{function.file}:{line}: the call to {name} is in a macro on a line of its own "
                "with no semicolon: such a line may belong to the statement below it (a pragma, "
                "an if, a for), so the call cannot be wrapped"
            )
            problems.append(_problem(what, blame(name), Action.MOVE, line=line, calls=name))
    for name, call in function.calls:
        if name not in wanted:
            continue
        line = function.source.lines(call)[0]
        try:
            found.append((name, _own_statement(call, function.source)))
        except Illegal as illegal:
            what = f"{function.file}:{line}: the call to {name} {illegal.what}"
            problems.append(_problem(what, blame(name), Action.MOVE, line=line, calls=name))
    return found


def _probes_inside_calls(
    sites: tuple[ProbeSite, ...], wrapped: dict[_Function, list[tuple[str, Spot]]]
) -> list[Problem]:
    """A probe of the caller inside a wrapped statement: in a lambda handed to
    the callee, say. The caller's position in its buffer is stale while the
    callee runs, so that probe would write over the callee's records."""
    problems: dict[tuple[str, int], Problem] = {}  # one per declaration and statement
    for function, calls in wrapped.items():
        for name, spot in calls:
            first, last = spot.lines
            for site in sites:
                inside = first < site.line <= last if site.before else first <= site.line < last
                if site.file == function.file and inside:
                    ref = site.marks[0].ref
                    what = (
                        f"{site.file}:{site.line}: this probe is inside a statement that calls "
                        f"{name}, which holds or leads to probes itself"
                    )
                    problems.setdefault((ref, first), _problem(what, ref, Action.MOVE, line=first))
    return list(problems.values())


def _lambdas_passed_to_calls(
    sites: tuple[ProbeSite, ...],
    wrapped: dict[_Function, list[tuple[str, Spot]]],
    blame_callee: Callable[[str], str],
) -> list[Problem]:
    """A lambda that records, defined earlier and named in a wrapped statement:
    `auto body = [&] { ... }; run_with(n, body);`. While the callee runs it may
    call the lambda, which records with the caller's stale position, as in
    `_probes_inside_calls`. A lambda that records and is kept in a way not
    followed here makes every wrapped statement of its function refused."""
    problems = []
    for function, calls in wrapped.items():
        if not calls:
            continue
        inner = [s.line for s in sites if s.file == function.file]
        inner += [spot.lines[0] for _, spot in calls]
        holders, loose = _recording(function, inner)

        for name, spot in calls:
            line = spot.lines[0]
            for used in sorted(_identifiers(spot.statements[0]) & holders.keys()):
                first, last = holders[used]
                what = (
                    f"{function.file}:{line}: the call to {name} is given {used}, which is or "
                    f"leads to a lambda that records (lines {first}-{last}); while {name} runs, "
                    "that lambda would write over its records"
                )
                ref = _blame_lambda(holders[used], function, sites, calls, blame_callee)
                problems.append(_problem(what, ref, Action.MOVE, line=line, lambda_=used))
            for first, last in loose:
                what = (
                    f"{function.file}:{line}: the call to {name} cannot be checked: the lambda "
                    f"at lines {first}-{last} records and is kept in a way the tool does not "
                    "follow (not called on the spot, passed to a call, or given a name); while "
                    f"{name} runs it might be called and write over its records"
                )
                ref = _blame_lambda((first, last), function, sites, calls, blame_callee)
                problems.append(_problem(what, ref, Action.MOVE, line=line))
    return problems


def _blame_lambda(
    lines: tuple[int, int],
    function: _Function,
    sites: tuple[ProbeSite, ...],
    calls: list[tuple[str, Spot]],
    blame_callee: Callable[[str], str],
) -> str:
    """The declaration to blame for a lambda that records: a probe inside it,
    else the declaration below a wrapped call inside it."""
    inside = [s.marks[0].ref for s in sites if s.file == function.file and _within([s.line], lines)]
    inner_calls = [name for name, spot in calls if _within([spot.lines[0]], lines)]
    return inside[0] if inside else blame_callee(inner_calls[0])


def _recording(
    function: _Function, inner: list[int]
) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]]]:
    """The names in a function that may hold a lambda that records, each with
    the lines of that lambda; and the lambdas that record but are kept where
    no name can be followed. A lambda records if a probe or a wrapped call is
    inside it, or if it names a holder. A name holds one if it is declared or
    assigned with a value that holds one: the lambda itself, in braces, behind
    a reference, or another holder copied or moved (calling a holder is not
    holding it). Grown until nothing is added."""
    source = function.source
    lambdas, bindings = [], []
    stack = [function.node.child_by_field_name("body")]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if node.type == "lambda_expression":
            lambdas.append(node)
        elif node.type == "init_declarator":
            bindings.append((node.child_by_field_name("declarator"), node))
        elif node.type == "assignment_expression":
            left = node.child_by_field_name("left")
            while left is not None and left.type in ("field_expression", "subscript_expression"):
                left = left.child_by_field_name("argument")  # `box.f = ...` holds in `box`
            bindings.append((left, node.child_by_field_name("right")))
    key = lambda node: (node.start_byte, node.end_byte)  # noqa: E731
    origin = {key(f): source.lines(f) for f in lambdas if _within(inner, source.lines(f))}
    holders: dict[str, tuple[int, int]] = {}
    grown = True
    while grown:
        grown = False
        for lambda_ in lambdas:
            used = sorted(_identifiers(lambda_) & holders.keys())
            if key(lambda_) not in origin and used:
                origin[key(lambda_)] = holders[used[0]]
                grown = True
        for target, value in bindings:
            if target is None or value is None:
                continue
            if value.type == "init_declarator":  # the value side: all but the name
                value = value.child_by_field_name("value")
                if value is None:
                    continue
            held = [origin[key(f)] for f in _descendants(value, "lambda_expression")
                    if key(f) in origin]
            held += [holders[n] for n in sorted(_held_names(value) & holders.keys())]
            for name in _identifiers(target) - holders.keys() if held else ():
                holders[name] = held[0]
                grown = True
    loose = [origin[key(f)] for f in lambdas if key(f) in origin and not _followed(f)]
    return holders, loose


def _descendants(node: Node, kind: str) -> list[Node]:
    found, stack = [], [node]
    while stack:
        current = stack.pop()
        stack.extend(current.children)
        if current.type == kind:
            found.append(current)
    return found


def _held_names(node: Node) -> set[str]:
    """Identifiers in an expression, except those only called."""
    def called(name: Node) -> bool:
        call = name.parent
        return call.type == "call_expression" and call.child_by_field_name("function") == name

    return {n.text.decode() for n in _descendants(node, "identifier") if not called(n)}


def _followed(lambda_: Node) -> bool:
    """Whether a lambda is called on the spot, passed to a call, or given a
    name: the uses `_recording` follows."""
    node = lambda_.parent
    while node is not None and node.type not in BLOCKS:
        if node.type in ("call_expression", "init_declarator", "assignment_expression"):
            return True
        if node.type.endswith("statement") or node.type == "declaration":
            return False
        node = node.parent
    return False


def _identifiers(node: Node) -> set[str]:
    found, stack = set(), [node]
    while stack:
        current = stack.pop()
        stack.extend(current.children)
        if current.type == "identifier":
            found.add(current.text.decode())
    return found


def _within(lines: list[int], span: tuple[int, int]) -> bool:
    return any(span[0] <= line <= span[1] for line in lines)


def _own_statement(call: Node, source: Source) -> Spot:
    """The statement a call is in, if that statement is the call and little else."""
    statement = call
    while statement.parent.type not in BLOCKS:
        statement = statement.parent
    if statement.start_byte in source.prefix_calls:
        raise Illegal(
            "is in a macro on a line of its own with no semicolon: such a line may belong to "
            "the statement below it (a pragma, an if, a for), so nothing can be put after it"
        )
    if statement.type not in ("expression_statement", "declaration"):
        raise Illegal("is part of a larger statement: a condition, a return, a loop without braces")
    try:
        spot = point(source, source.lines(statement)[0])
    except Illegal:
        spot = None
    if spot is None or spot.statements[0] != statement:
        raise Illegal("shares its line with other code")
    try:
        check(spot, must_leave_at_end=True)
        _can_insert(source, source.lifted(spot.lines[0]), spot.lines[1] + 1)
    except Illegal as illegal:
        raise Illegal(f"cannot be wrapped: {illegal.what}") from None
    return spot


def _can_insert(source: Source, *lines: int) -> None:
    for line in lines:
        reason = source.cannot_insert_before(line)
        if reason is not None:
            raise Illegal(f"nothing can be put in front of line {line}: {reason}")


def _scope(
    function: _Function,
    is_entry: bool,
    sites: tuple[ProbeSite, ...],
    wrapped: dict[_Function, list[tuple[str, Spot]]],
) -> ScopeSite:
    source = function.source
    spots = list(dict.fromkeys(spot for _, spot in wrapped[function]))
    call_sites = tuple((source.lifted(spot.lines[0]), spot.lines[1]) for spot in spots)
    needs = [site.line for site in sites if function.holds(site)] + [a for a, _ in call_sites]
    called_from = sum(
        name == function.name for calls in wrapped.values() for name, _ in dict.fromkeys(calls)
    )
    return ScopeSite(
        function=function.name,
        file=function.file,
        line=_entry_line(function, needs) if is_entry else _scope_line(function, needs),
        is_kernel_entry=is_entry,
        call_sites=call_sites,
        lines=function.lines,
        called_from=called_from,
    )


def _scope_line(function: _Function, needs: list[int]) -> int:
    """Rule 12, for a function other than the entry: before the first
    statement of the function body that holds a probe or a wrapped call.

    When that statement is an `#if` and one of its branches holds everything
    that needs the scope object, the object goes inside that branch: bodies
    wrapped whole in an `#if` are common, and a scope object that lives
    through all the set-up code keeps a register busy for nothing. Placing it
    late costs nothing here: before it there is nothing to record.
    """
    source, block = function.source, function.node.child_by_field_name("body")
    while True:
        first = next((s for s in statements(block) if _holds_any(s, needs, source)), None)
        if first is None:
            raise Illegal("found no statement in the function that holds a probe or a call")
        inside = _branch_holding(first, needs, source)
        if inside is None:
            return _line_before(first, source)
        block = inside


def _entry_line(function: _Function, needs: list[int]) -> int:
    """Where the scope object of the kernel's entry function goes: before the
    first statement of its body, so that the entry anchor is where the kernel
    starts and a warp that returns early is still seen. When the whole body is
    one `#if`, before the first statement of the branch with the probes."""
    source, block = function.source, function.node.child_by_field_name("body")
    while True:
        found = statements(block)
        if not found:
            raise Illegal("the entry function has an empty body")
        inside = _branch_holding(found[0], needs, source) if len(found) == 1 else None
        if inside is None:
            return _line_before(found[0], source)
        block = inside


def _branch_holding(node: Node, lines: list[int], source: Source) -> Node | None:
    """If `node` is an `#if` and one of its branches holds every one of `lines`,
    that branch. The scope object can go inside it only then: it is destroyed
    where the branch ends."""
    if node.type not in _IF_BLOCKS:
        return None
    branches = [node]
    while branches[-1].child_by_field_name("alternative"):
        branches.append(branches[-1].child_by_field_name("alternative"))
    for branch in branches:
        if all(any(_holds_any(s, [n], source) for s in statements(branch)) for n in lines):
            return branch
    return None


def _line_before(statement: Node, source: Source) -> int:
    """The line a scope object goes before, in front of `statement`."""
    line = source.lines(statement)[0]
    if source.span(line, line).code_start != statement.start_byte:
        raise Illegal(
            "the first statement that needs the scope object shares its line with other code",
            line=line,
        )
    _can_insert(source, source.lifted(line))
    return source.lifted(line)


def _holds_any(node: Node, lines: list[int], source: Source) -> bool:
    first, last = source.lines(node)
    return any(first <= line <= last for line in lines)


def _problem(what: str, ref: str, action: Action, **measured: object) -> Problem:
    return Problem(
        check=Check.INPUT,
        what=what,
        measured=measured,
        where=f"{FILE_NAME}:{ref}",
        action=action,
        who="agent",
    )
