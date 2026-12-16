"""Canonical formatter for .future source files.

Renders from the token stream — comments are tokens, so nothing is
dropped or re-anchored — and verifies from the AST: the rendered text
is re-parsed and compared position-insensitively before anything is
written. If the round-trip is not identity, fmt refuses to write and
fails, like the rest of the toolchain.

Canonical style: 4-space indent; one field per line, source field
order preserved (fmt re-layouts, it never reorders); single space
after ':'; no space before ',', '.', ':', ')'; single space before a
trailing comment; blank lines only between top-level declarations and
between workflow items, with comments binding to the declaration that
follows them.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass

from future import lexer as lx
from future import nodes, parser

INDENT = "    "
_STRUCTURAL = frozenset(
    {"agent", "workflow", "schema", "step", "fork", "branch", "gate"}
)
_NO_SPACE_BEFORE = frozenset({",", ".", ":", ")"})
_GLUE_AFTER = frozenset({"(", "."})
_STRING_ESCAPES = (("\\", "\\\\"), ('"', '\\"'), ("\n", "\\n"), ("\t", "\\t"))


class RoundTripError(Exception):
    """Raised when rendered output does not re-parse to an equal AST."""


def _token_text(tok: lx.Token) -> str:
    if tok.kind == "STRING":
        text = str(tok.value)
        for ch, rep in _STRING_ESCAPES:
            text = text.replace(ch, rep)
        return '"' + text + '"'
    if tok.kind == "NUMBER" and isinstance(tok.value, float):
        return repr(tok.value)
    return str(tok.value)


def render(source: str) -> str:
    """Render .future source in canonical form, comments preserved."""
    toks = lx.tokenize_all(source)
    lines: list[str] = []
    cur = ""
    glue = False
    depth = 0
    stack: list[str] = []  # block kind per open brace
    first_in_block: list[bool] = []  # blank-line bookkeeping per brace
    first_top = True
    stmt_kind = ""  # kind of the statement that opened the current brace
    last_line = -1  # source line of the last non-comment token

    def flush() -> None:
        nonlocal cur
        if cur:
            lines.append(INDENT * depth + cur)
            cur = ""

    def blank_before_statement() -> None:
        # A leading comment run binds to the statement that follows it,
        # so the blank line goes before the run, not after it.
        run = len(lines)
        while run > 0 and lines[run - 1].lstrip().startswith("#"):
            run -= 1
        if run == 0:
            return
        lines.insert(run, "")

    def start_statement() -> None:
        nonlocal first_top, glue
        flush()
        glue = False
        if depth == 0:
            if not first_top:
                blank_before_statement()
            first_top = False
        elif stack[-1] == "workflow":
            if not first_in_block[-1]:
                blank_before_statement()
            first_in_block[-1] = False

    n = len(toks)
    for idx, tok in enumerate(toks):
        if tok.kind == "EOF":
            break
        if tok.kind == "COMMENT":
            text = str(tok.value).rstrip()
            if tok.line == last_line:
                if cur:
                    cur += " " + text
                elif lines:
                    lines[-1] += " " + text
            else:
                flush()
                lines.append(INDENT * depth + text)
            continue
        nxt = toks[idx + 1] if idx + 1 < n else None
        field_start = (
            tok.kind in ("IDENT", "KEYWORD")
            and nxt is not None
            and nxt.kind == "OP"
            and nxt.value == ":"
        )
        structural = (
            tok.kind == "KEYWORD"
            and str(tok.value) in _STRUCTURAL
            and not field_start
        )
        if field_start or structural:
            start_statement()
            cur = _token_text(tok)
            if structural:
                stmt_kind = str(tok.value)
            last_line = tok.line
            continue
        if tok.kind == "OP" and tok.value == "}":
            flush()
            depth -= 1
            stack.pop()
            first_in_block.pop()
            lines.append(INDENT * depth + "}")
            last_line = tok.line
            continue
        if tok.kind == "OP" and tok.value == "{":
            cur += " {"
            flush()
            depth += 1
            stack.append(stmt_kind)
            first_in_block.append(True)
            last_line = tok.line
            continue
        piece = _token_text(tok)
        if not cur:
            cur = piece
        elif piece in _NO_SPACE_BEFORE or glue:
            cur += piece
        else:
            cur += " " + piece
        glue = piece in _GLUE_AFTER
        last_line = tok.line

    flush()
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def ast_key(node: object) -> object:
    """Position-insensitive AST fingerprint for round-trip comparison."""
    if is_dataclass(node):
        parts = []
        for field in fields(node):
            if field.name in ("line", "col"):
                continue
            parts.append((field.name, ast_key(getattr(node, field.name))))
        return (type(node).__name__, tuple(parts))
    if isinstance(node, tuple):
        return tuple(ast_key(item) for item in node)
    return (type(node).__name__, node)


def format_source(source: str) -> str:
    """Format source; raises RoundTripError if the AST would change."""
    program = parser.parse(source)
    rendered = render(source)
    if ast_key(program) != ast_key(parser.parse(rendered)):
        raise RoundTripError("fmt output does not round-trip to an equal AST")
    return rendered
