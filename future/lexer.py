"""Tokenizer for the FUTURE agent orchestration language.

Strict by design, matching the language's deny-by-default philosophy:
unknown characters and malformed tokens are hard errors, never silently
skipped. Every token carries its source position for diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass


class LexError(Exception):
    """Raised when source text cannot be tokenized."""

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(f"line {line}, col {col}: {message}")
        self.line = line
        self.col = col


@dataclass(frozen=True)
class Token:
    """A single lexical token with its source position."""

    kind: str
    value: object
    line: int
    col: int


KEYWORDS = frozenset(
    {
        "agent", "workflow", "schema", "step", "fork", "branch", "gate",
        "when", "input", "output", "yields", "requires", "retry", "backoff",
        "timeout", "validate", "true", "false",
    }
)

TWO_CHAR_OPS = frozenset({"==", "!=", "<=", ">="})
SINGLE_CHARS = frozenset("{}()[],:.;=<>+-*/")

_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


class Lexer:
    """Streaming tokenizer for .future source text."""

    def __init__(self, source: str) -> None:
        self._src = source
        self._pos = 0
        self._line = 1
        self._col = 1

    def tokens(self) -> list[Token]:
        """Tokenize the whole source; the final token is always EOF.

        Comment tokens are dropped here — the parser never sees them;
        `all_tokens` keeps them for tooling (fmt).
        """
        out: list[Token] = []
        while True:
            tok = self._next_token()
            if tok.kind != "COMMENT":
                out.append(tok)
            if tok.kind == "EOF":
                return out

    def all_tokens(self) -> list[Token]:
        """Tokenize the whole source including COMMENT tokens."""
        out: list[Token] = []
        while True:
            tok = self._next_token()
            out.append(tok)
            if tok.kind == "EOF":
                return out

    # ------------------------------------------------------------------
    # internals

    def _peek(self, offset: int = 0) -> str:
        idx = self._pos + offset
        if idx >= len(self._src):
            return ""
        return self._src[idx]

    def _advance(self) -> str:
        ch = self._src[self._pos]
        self._pos += 1
        if ch == "\n":
            self._line += 1
            self._col = 1
        else:
            self._col += 1
        return ch

    def _skip_trivia(self) -> None:
        while self._peek() in (" ", "\t", "\r", "\n"):
            self._advance()

    def _comment(self, line: int, col: int) -> Token:
        chars: list[str] = []
        while self._peek() not in ("", "\n"):
            chars.append(self._advance())
        return Token("COMMENT", "".join(chars), line, col)

    def _next_token(self) -> Token:
        self._skip_trivia()
        line, col = self._line, self._col
        ch = self._peek()
        if ch == "":
            return Token("EOF", None, line, col)
        if ch == "#":
            return self._comment(line, col)
        if ch == '"':
            return self._string(line, col)
        if ch.isdigit():
            return self._number(line, col)
        if ch.isalpha() or ch == "_":
            return self._ident(line, col)
        pair = ch + self._peek(1)
        if pair in TWO_CHAR_OPS:
            self._advance()
            self._advance()
            return Token("OP", pair, line, col)
        if ch in SINGLE_CHARS:
            self._advance()
            return Token("OP", ch, line, col)
        raise LexError(f"unexpected character {ch!r}", line, col)

    def _string(self, line: int, col: int) -> Token:
        self._advance()  # opening quote
        parts: list[str] = []
        while True:
            ch = self._peek()
            if ch == "":
                raise LexError("unterminated string", line, col)
            if ch == '"':
                self._advance()
                return Token("STRING", "".join(parts), line, col)
            if ch == "\\":
                self._advance()
                esc = self._peek()
                if esc == "":
                    raise LexError("unterminated escape sequence", self._line, self._col)
                mapped = _ESCAPES.get(esc)
                if mapped is None:
                    raise LexError(f"unknown escape sequence \\{esc}", self._line, self._col)
                parts.append(mapped)
                self._advance()
                continue
            parts.append(self._advance())

    def _number(self, line: int, col: int) -> Token:
        digits: list[str] = []
        while self._peek().isdigit():
            digits.append(self._advance())
        if self._peek() == "." and self._peek(1).isdigit():
            digits.append(self._advance())
            while self._peek().isdigit():
                digits.append(self._advance())
            return Token("NUMBER", float("".join(digits)), line, col)
        return Token("NUMBER", int("".join(digits)), line, col)

    def _ident(self, line: int, col: int) -> Token:
        chars: list[str] = []
        while True:
            ch = self._peek()
            if ch.isalnum() or ch == "_":
                chars.append(self._advance())
            else:
                break
        word = "".join(chars)
        if word in KEYWORDS:
            return Token("KEYWORD", word, line, col)
        return Token("IDENT", word, line, col)


def tokenize(source: str) -> list[Token]:
    """Tokenize .future source text into a token list ending in EOF."""
    return Lexer(source).tokens()


def tokenize_all(source: str) -> list[Token]:
    """Tokenize .future source text including COMMENT tokens (for fmt)."""
    return Lexer(source).all_tokens()
