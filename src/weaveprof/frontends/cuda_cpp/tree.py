"""The syntax tree of one C++ source file, and how lines map onto it.

Responsible for: parsing a file without preprocessing it; turning a range of
lines into bytes; finding the block those bytes lie in and the children of
that block they touch.
Not responsible for: any rule about where a probe may go (local).

The tree comes from tree-sitter. It needs no compiler flags, and where it
cannot read something (a macro in a function header, say) it leaves an
ERROR node there and reads on (UI 5).
"""

import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter
import tree_sitter_cpp
from tree_sitter import Node

_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_cpp.language()))

# Nodes whose children are statements in sequence. A range of lines is legal
# only if it covers whole children of one such node.
BLOCKS = frozenset(
    {
        "compound_statement",
        "case_statement",
        "preproc_if",
        "preproc_ifdef",
        "preproc_else",
        "preproc_elif",
        "preproc_elifdef",
    }
)
LOOPS = frozenset({"for_statement", "for_range_loop", "while_statement", "do_statement"})
MACROS = frozenset({"preproc_def", "preproc_function_def"})

# Lines that belong to the statement below them ("prefix lines"), as
# `#pragma unroll` does, and as a macro that expands to a pragma, an `if (...)`
# or a `for (...)` does. Three kinds:
#   - a `#pragma` line;
#   - a line holding nothing but `_Pragma(...)`, or a macro name in capitals
#     (leading underscores allowed) with or without arguments, and no
#     semicolon. The parser would read it and the statement below as one
#     broken declaration, so the line is hidden from it; the names of calls in
#     its arguments are kept, so that such a call is not missed;
#   - a line holding nothing but some other call with no semicolon, such as
#     `unroll_hint()`, that the parser reads as a statement missing its
#     semicolon.
# A line that starts inside a comment or a string is none of these.
_PRAGMA_LINE = re.compile(rb"[ \t]*#[ \t]*pragma\b")
_MACRO_LINE = re.compile(
    rb"[ \t]*((?:_Pragma|_{0,2}[A-Z][A-Z0-9_]+)[ \t]*(\((?:[^()]|\([^()]*\))*\))?)"
    rb"[ \t]*(?://.*)?\r?"
)
_CALL = re.compile(rb"([A-Za-z_]\w*)\s*\(")
_IN_TEXT = frozenset({"comment", "string_content", "raw_string_content", "escape_sequence"})
# Statements whose body need not be in braces.
_UNBRACED_PARENTS = frozenset(
    {
        "if_statement",
        "else_clause",
        "for_statement",
        "for_range_loop",
        "while_statement",
        "do_statement",
        "labeled_statement",
    }
)


@dataclass(frozen=True)
class Source:
    """One parsed file. Lines are counted from 1 and end at a line feed only,
    the way `grep -n` and `sed -n` count them."""

    # The file as the parser saw it: macro names on their own blanked out. It
    # is for reading the tree only. Anything written out (the instrumented
    # copy, an echoed line) must be made from `raw`, the file as it is.
    data: bytes
    raw: bytes  # the file as it is, of the same length
    root: Node
    line_starts: tuple[int, ...]  # byte offset of each line, plus the end of the file
    prefixes: frozenset[int]  # prefix lines (see above)
    prefix_calls: frozenset[int]  # start bytes of the statements on the third kind of prefix line
    hidden_calls: tuple[tuple[int, str], ...]  # (line, name) of calls on hidden prefix lines
    memo: dict = field(default_factory=dict, compare=False)

    @property
    def line_count(self) -> int:
        return len(self.line_starts) - 1

    def text(self, line: int) -> str:
        """The source text of one line, without surrounding whitespace."""
        raw = self.raw[self.line_starts[line - 1] : self.line_starts[line]]
        return raw.decode(errors="replace").strip()

    def lifted(self, line: int) -> int:
        """The line that something placed in front of the statement on `line`
        goes before: above the prefix lines that belong to that statement."""
        above = line - 1
        while above >= 1 and (self._crossable(above) or self.span(above, above) is None):
            if above in self.prefixes:
                line = above
            above -= 1
        return line

    def cannot_insert_before(self, line: int) -> str | None:
        """Why a new line cannot be put in front of `line`, if it cannot."""
        byte = self.line_starts[line - 1]
        if byte == 0 or byte >= len(self.data):
            return None
        if self.data[self.line_starts[line - 2] : byte].rstrip().endswith(b"\\"):
            return "the line above ends in a backslash"
        above = line - 1
        while above > 1 and self.span(above, above) is None:
            above -= 1
        if self._unbraced_body(above):
            return (
                f"line {above} is a call with no semicolon that the parser reads as the body "
                "of an unbraced if, for, while or else; whether it is that body or a macro "
                "that belongs to the statement below cannot be told, and a new line between "
                "the two would change which statement the if or loop controls"
            )
        node = self.root.descendant_for_byte_range(byte - 1, byte)
        if node.child_count == 0 and node.start_byte < byte < node.end_byte:
            return "that is in the middle of a comment or a string"
        return None

    def _crossable(self, line: int) -> bool:
        """Whether something lifted above the statement below may pass this line."""
        return line in self.prefixes and not self._unbraced_body(line)

    def _unbraced_body(self, line: int) -> bool:
        """Whether this line is a call-like prefix line (the third kind) that
        the parser reads as the body of an unbraced if, for, while or else."""
        span = self.span(line, line)
        if line not in self.prefixes or span is None:
            return False
        node = self.root.descendant_for_byte_range(span.code_start, span.code_start)
        while node.parent is not None and not (
            node.type == "expression_statement" and node.start_byte in self.prefix_calls
        ):
            node = node.parent
        return node.parent is not None and node.parent.type in _UNBRACED_PARENTS

    def span(self, first: int, last: int) -> "Span | None":
        """The bytes these lines cover, whitespace trimmed; None if they hold no code."""
        start, end = self.line_starts[first - 1], self.line_starts[last]
        chunk = self.data[start:end]
        start += len(chunk) - len(chunk.lstrip())
        end = start + len(chunk.strip())
        code_start, code_end = start, end
        while code_start < code_end:
            head = self.root.descendant_for_byte_range(code_start, code_start)
            tail = self.root.descendant_for_byte_range(code_end - 1, code_end - 1)
            if head.type == "comment":
                code_start = min(head.end_byte, code_end)
            elif tail.type == "comment":
                code_end = max(tail.start_byte, code_start)
            else:
                return Span(start, end, code_start, code_end)
            inner = self.data[code_start:code_end]
            code_start += len(inner) - len(inner.lstrip())
            code_end = code_start + len(inner.strip())
        return None

    def end(self, node: Node) -> int:
        """Where a node ends. Preprocessor nodes include the newline after them; this does not."""
        return node.start_byte + len(self.data[node.start_byte : node.end_byte].rstrip())

    def lines(self, node: Node) -> tuple[int, int]:
        """First and last line of a node."""
        first = bisect_right(self.line_starts, node.start_byte)
        return first, bisect_right(self.line_starts, max(node.start_byte, self.end(node) - 1))

    def rest_of_line(self, node: Node) -> str:
        """What follows a node on the line it ends on."""
        end = self.end(node)
        line_end = self.line_starts[bisect_right(self.line_starts, max(node.start_byte, end - 1))]
        return self.data[end:line_end].decode(errors="replace").strip()


@dataclass(frozen=True)
class Span:
    """Bytes covered by some lines: [start, end) with the comments at either
    end, [code_start, code_end) without them."""

    start: int
    end: int
    code_start: int
    code_end: int


def parse(raw: bytes) -> Source:
    """Parse one file and find its prefix lines."""
    lines = raw.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    data, starts, hidden, calls_in = bytearray(raw), [0], set(), []
    for number, line in enumerate(lines, start=1):
        macro = _MACRO_LINE.fullmatch(line)
        if macro:
            begin, end = (starts[-1] + offset for offset in macro.span(1))
            data[begin:end] = b" " * (end - begin)
            hidden.add(number)
            args = macro.group(2) or b""
            calls_in += [(number, name.decode()) for name in _CALL.findall(args)]
        elif _PRAGMA_LINE.match(line):
            hidden.add(number)
        starts.append(min(starts[-1] + len(line) + 1, len(raw)))
    root = _PARSER.parse(bytes(data)).root_node
    source = Source(bytes(data), raw, root, tuple(starts), frozenset(), frozenset(), ())
    calls = {node.start_byte: line for node, line in _call_lines(source)}
    candidates = hidden | set(calls.values())
    prefixes = {n for n in candidates if not _starts_in_text(source, n)}
    kept = frozenset(start for start, line in calls.items() if line in prefixes)
    hidden_calls = tuple((n, name) for n, name in calls_in if n in prefixes)
    return Source(bytes(data), raw, root, tuple(starts), frozenset(prefixes), kept, hidden_calls)


def _call_lines(source: Source):
    """Statements that are a call alone on a line with no semicolon after it."""
    stack = [source.root]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        named = [child for child in node.named_children if child.type != "comment"]
        if node.type != "expression_statement" or len(named) != 1:
            continue
        last, call = node.children[-1], named[0]
        if not (last.is_missing and last.type == ";" and call.type == "call_expression"):
            continue
        first, final = source.lines(node)
        span = source.span(first, first)
        if first == final and span is not None and span.code_start == node.start_byte:
            if not source.rest_of_line(node) or source.rest_of_line(node).startswith("//"):
                yield node, first


def _starts_in_text(source: Source, line: int) -> bool:
    """Whether the first character of a line is inside a comment or a string.
    Looked at in the file as it is: a hidden macro name is blank in `data`."""
    chunk = source.raw[source.line_starts[line - 1] : source.line_starts[line]]
    start = source.line_starts[line - 1] + len(chunk) - len(chunk.lstrip())
    leaf = source.root.descendant_for_byte_range(start, start)
    return leaf.type in _IN_TEXT or (leaf.child_count == 0 and leaf.start_byte < start)


def parse_files(names: Iterable[str], source_dir: Path) -> dict[str, Source]:
    """Parse each named file of the source directory, keeping the order of the names."""
    return {name: parse((source_dir / name).read_bytes()) for name in names}


def block_around(span: Span, source: Source) -> Node:
    """The innermost block the code of `span` lies in; the file itself if none.

    A comment after the last statement of an `#else` branch belongs, in the
    tree, to the block around the branch: so the block is chosen by the code
    alone. A node that the span covers as a whole is not entered: the span
    selects it, it does not lie inside it. For example, with

        for (...) {      line 10
            work();      line 11
        }                line 12

    lines 10 to 12 select the `for`: its body starts on line 10 too, but after
    the word `for`, so it does not contain them. Line 11 lies in the body.
    """
    node = block = source.root
    while True:
        inner = [
            child
            for child in node.children
            if child.start_byte <= span.code_start
            and span.code_end <= child.end_byte
            and not (span.start <= child.start_byte and source.end(child) <= span.end)
        ]
        if not inner:
            return block
        node = inner[0]
        if node.type in BLOCKS:
            block = node


@dataclass(frozen=True)
class Touch:
    """A child of a block that overlaps some bytes."""

    node: Node
    # False for a brace, an `#else`, the condition of an `#if`: children of a
    # block that are not statements in its sequence.
    is_statement: bool
    is_inside: bool  # the child lies wholly within the bytes

    @property
    def whole(self) -> bool:
        return self.is_statement and self.is_inside


def is_statement(block: Node, index: int) -> bool:
    """Whether a child of a block is one of its statements in sequence: not a
    brace, an `#else`, the condition of an `#if`, or a comment."""
    child = block.children[index]
    return child.is_named and child.type != "comment" and block.field_name_for_child(index) is None


def statements(block: Node) -> list[Node]:
    """The statements of a block, in order."""
    return [child for index, child in enumerate(block.children) if is_statement(block, index)]


def touched(block: Node, span: Span, source: Source) -> list[Touch]:
    """Children of `block` that overlap `span`, comments left out."""
    found = []
    for index, child in enumerate(block.children):
        if child.type == "comment":
            continue
        if source.end(child) <= span.start or child.start_byte >= span.end:
            continue
        is_statement_ = is_statement(block, index)
        is_inside = span.start <= child.start_byte and source.end(child) <= span.end
        found.append(Touch(child, is_statement_, is_inside))
    return found


_OPENERS = frozenset({"{", "#if", "#ifdef", "#ifndef"})
_CLOSERS = frozenset({"}", "#endif"})
_CONDITIONAL_DIRECTIVES = frozenset({b"#if", b"#ifdef", b"#ifndef", b"#elif", b"#else", b"#endif"})


def first_error(node: Node) -> Node | None:
    """The first place under `node` that the parser could not read, if any.

    That is an ERROR node, a token the parser had to make up, or a conditional
    directive standing on its own: an `#else` or `#endif` whose `#if` the
    parser did not match is read as an ordinary directive and raises no error.
    """
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type == "ERROR" or current.is_missing or is_stray_conditional(current):
            return current
        stack.extend(reversed(current.children))
    return None


def is_stray_conditional(node: Node) -> bool:
    if node.type != "preproc_call":
        return False
    return node.child_by_field_name("directive").text in _CONDITIONAL_DIRECTIVES


def stray_conditional(node: Node, source: Source) -> Node | None:
    """The first conditional directive anywhere under `node` that stands on
    its own. Remembered per node: every probe in a function asks again."""
    key = ("stray", node.id)
    if key not in source.memo:
        stack, found = [node], None
        while stack and found is None:
            current = stack.pop()
            found = current if is_stray_conditional(current) else None
            stack.extend(reversed(current.children))
        source.memo[key] = found
    return source.memo[key]


def lost_structure(node: Node) -> Node | None:
    """The first sign under `node` that the parser lost track of braces or of
    `#if` nesting: after that, which block a line belongs to cannot be trusted.

    An error that keeps its braces balanced (a macro in a function header, an
    unusual `asm` operand, a missing semicolon) is local and is not reported.
    """
    if is_stray_conditional(node):
        return node
    stack = [node] if node.has_error else []
    while stack:
        current = stack.pop()
        if current.is_missing and current.type in _OPENERS | _CLOSERS:
            return current
        if current.type == "ERROR" and _unbalanced(current):
            return current
        stack.extend(child for child in reversed(current.children) if child.has_error)
    return None


def _unbalanced(error: Node) -> bool:
    """Whether an ERROR node opens more braces or `#if`s than it closes, or fewer."""
    depth, stack = 0, [error]
    while stack:
        current = stack.pop()
        depth += (current.type in _OPENERS) - (current.type in _CLOSERS)
        stack.extend(current.children)
    return depth != 0
