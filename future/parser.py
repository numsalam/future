"""Recursive-descent parser for the FUTURE agent orchestration language.

Builds the AST from future.nodes out of the token stream produced by
future.lexer. Syntax only: semantic checks (grant coverage, dependency
cycles, duplicate names) live in the static checker per SPEC.md §9.

Field lists are self-delimiting: a comma followed by `IDENT :` always
opens a new field and never continues a list, so contextual field names
(model, grants, budget, ...) need no reserved keywords.
"""

from __future__ import annotations

from future import lexer as lx
from future import nodes


class ParseError(Exception):
    """Raised when the token stream does not match the grammar."""

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(f"line {line}, col {col}: {message}")
        self.line = line
        self.col = col


_TYPE_NAMES = frozenset({"string", "number", "list", "map", "bool"})
_BUDGET_UNITS = frozenset({"tokens", "usd", "seconds"})
_GRANT_SCOPES = frozenset({"read", "mutate"})
_BACKOFF_MODES = frozenset({"linear", "exponential"})
_CMP_OPS = frozenset({"==", "!=", "<", ">", "<=", ">="})


class Parser:
    """Recursive-descent parser over a token list ending in EOF."""

    def __init__(self, tokens: list[lx.Token]) -> None:
        self._toks = tokens
        self._pos = 0

    # ------------------------------------------------------------------
    # token helpers

    def _peek(self, offset: int = 0) -> lx.Token:
        idx = min(self._pos + offset, len(self._toks) - 1)
        return self._toks[idx]

    def _advance(self) -> lx.Token:
        tok = self._toks[self._pos]
        if tok.kind != "EOF":
            self._pos += 1
        return tok

    def _describe(self, tok: lx.Token) -> str:
        if tok.kind == "EOF":
            return "end of file"
        return f"{tok.kind} {tok.value!r}"

    def _error(self, message: str, tok: lx.Token) -> ParseError:
        return ParseError(message, tok.line, tok.col)

    def _expect_op(self, op: str) -> lx.Token:
        tok = self._peek()
        if tok.kind == "OP" and tok.value == op:
            return self._advance()
        raise self._error(f"expected {op!r}, got {self._describe(tok)}", tok)

    def _expect_keyword(self, kw: str) -> lx.Token:
        tok = self._peek()
        if tok.kind == "KEYWORD" and tok.value == kw:
            return self._advance()
        raise self._error(f"expected keyword {kw!r}, got {self._describe(tok)}", tok)

    def _expect_ident(self) -> lx.Token:
        tok = self._peek()
        if tok.kind == "IDENT":
            return self._advance()
        raise self._error(f"expected identifier, got {self._describe(tok)}", tok)

    def _at_op(self, op: str) -> bool:
        tok = self._peek()
        return tok.kind == "OP" and tok.value == op

    def _at_keyword(self, kw: str) -> bool:
        tok = self._peek()
        return tok.kind == "KEYWORD" and tok.value == kw

    def _at_field_start(self) -> bool:
        """True when IDENT or KEYWORD followed by ':' opens a new field.

        Field names may collide with structural keywords (e.g. the step
        field 'agent:'); the trailing ':' plus the enclosing field loop
        disambiguate them from structural uses.
        """
        tok = self._peek()
        nxt = self._peek(1)
        if tok.kind not in ("IDENT", "KEYWORD"):
            return False
        return nxt.kind == "OP" and nxt.value == ":"

    def _list_continues(self, kinds: tuple[str, ...]) -> bool:
        """A comma continues a list unless IDENT+':' opens a new field."""
        if not self._at_op(","):
            return False
        first = self._peek(1)
        if first.kind not in kinds:
            return False
        if first.kind == "IDENT":
            nxt = self._peek(2)
            if nxt.kind == "OP" and nxt.value == ":":
                return False
        return True

    def _skip_field_comma(self) -> None:
        if self._at_op(","):
            self._advance()

    # ------------------------------------------------------------------
    # shared value parsers

    def _model_ref(self) -> nodes.ModelRef:
        tok = self._peek()
        if tok.kind in ("IDENT", "STRING"):
            self._advance()
            return nodes.ModelRef(name=tok.value, literal_string=tok.kind == "STRING")
        raise self._error(
            f"expected model name (identifier or string), got {self._describe(tok)}", tok
        )

    def _string_value(self, what: str) -> str:
        tok = self._peek()
        if tok.kind != "STRING":
            raise self._error(f"expected {what} string, got {self._describe(tok)}", tok)
        self._advance()
        return tok.value

    def _int_value(self, what: str) -> int:
        tok = self._peek()
        if tok.kind != "NUMBER" or not isinstance(tok.value, int):
            raise self._error(f"expected {what} as an integer, got {self._describe(tok)}", tok)
        self._advance()
        return tok.value

    def _qualified_name(self) -> str:
        parts = [self._expect_ident().value]
        while self._at_op("."):
            self._advance()
            parts.append(self._expect_ident().value)
        return ".".join(parts)

    def _type_name(self) -> str:
        tok = self._expect_ident()
        if tok.value not in _TYPE_NAMES:
            raise self._error(f"unknown type {tok.value!r}", tok)
        return tok.value

    # ------------------------------------------------------------------
    # program / declarations

    def parse_program(self) -> nodes.Program:
        decls: list[nodes.Declaration] = []
        while self._peek().kind != "EOF":
            decls.append(self._declaration())
        return nodes.Program(declarations=tuple(decls))

    def _declaration(self) -> nodes.Declaration:
        tok = self._peek()
        if tok.kind == "KEYWORD" and tok.value == "agent":
            return self._agent_decl()
        if tok.kind == "KEYWORD" and tok.value == "workflow":
            return self._workflow_decl()
        if tok.kind == "KEYWORD" and tok.value == "schema":
            return self._schema_decl()
        raise self._error(
            "expected 'agent', 'workflow', or 'schema' declaration, "
            f"got {self._describe(tok)}",
            tok,
        )

    # --- agent -----------------------------------------------------------

    def _agent_decl(self) -> nodes.AgentDecl:
        kw = self._expect_keyword("agent")
        name = self._expect_ident().value
        self._expect_op("{")
        model: nodes.ModelRef | None = None
        system: str | None = None
        grants: list[nodes.Grant] = []
        budgets: list[nodes.Budget] = []
        retries: int | None = None
        seen: set[str] = set()
        while not self._at_op("}"):
            if not self._at_field_start():
                tok = self._peek()
                raise self._error(f"expected agent field, got {self._describe(tok)}", tok)
            field_tok = self._advance()
            self._expect_op(":")
            fname = field_tok.value
            if fname in seen:
                raise self._error(f"duplicate agent field {fname!r}", field_tok)
            seen.add(fname)
            if fname == "model":
                model = self._model_ref()
            elif fname == "system":
                system = self._string_value("system prompt")
            elif fname == "grants":
                grants = self._grants_list()
            elif fname == "budget":
                budgets = self._budgets_list()
            elif fname == "retries":
                retries = self._int_value("retries")
            else:
                raise self._error(f"unknown agent field {fname!r}", field_tok)
            self._skip_field_comma()
        self._expect_op("}")
        if model is None:
            raise self._error(f"agent {name!r} is missing required field 'model'", kw)
        return nodes.AgentDecl(
            name=name,
            model=model,
            system=system,
            grants=tuple(grants),
            budgets=tuple(budgets),
            retries=retries,
            line=kw.line,
            col=kw.col,
        )

    def _grants_list(self) -> list[nodes.Grant]:
        grants = [self._grant()]
        while self._list_continues(("IDENT",)):
            self._advance()
            grants.append(self._grant())
        return grants

    def _grant(self) -> nodes.Grant:
        tok = self._peek()
        tool = self._qualified_name()
        scope = "read"
        nxt = self._peek()
        if nxt.kind == "IDENT" and nxt.value in _GRANT_SCOPES:
            self._advance()
            scope = nxt.value
        return nodes.Grant(tool=tool, scope=scope, line=tok.line, col=tok.col)

    def _budgets_list(self) -> list[nodes.Budget]:
        budgets = [self._budget()]
        while self._list_continues(("NUMBER",)):
            self._advance()
            budgets.append(self._budget())
        return budgets

    def _budget(self) -> nodes.Budget:
        tok = self._peek()
        if tok.kind != "NUMBER":
            raise self._error(f"expected budget amount, got {self._describe(tok)}", tok)
        self._advance()
        unit_tok = self._peek()
        if unit_tok.kind != "IDENT" or unit_tok.value not in _BUDGET_UNITS:
            raise self._error(
                "expected budget unit (tokens/usd/seconds), "
                f"got {self._describe(unit_tok)}",
                unit_tok,
            )
        self._advance()
        return nodes.Budget(
            amount=tok.value, unit=unit_tok.value, line=tok.line, col=tok.col
        )

    # --- workflow ----------------------------------------------------------

    def _workflow_decl(self) -> nodes.WorkflowDecl:
        kw = self._expect_keyword("workflow")
        name = self._expect_ident().value
        self._expect_op("{")
        inputs: list[nodes.InputDecl] = []
        items: list[nodes.WorkflowItem] = []
        while not self._at_op("}"):
            if self._at_keyword("input"):
                inputs.extend(self._inputs_list())
            elif self._at_keyword("output"):
                items.append(self._output_decl())
            elif self._at_keyword("step"):
                items.append(self._step_decl())
            elif self._at_keyword("fork"):
                items.append(self._fork_decl())
            elif self._at_keyword("gate"):
                items.append(self._gate_decl())
            else:
                tok = self._peek()
                raise self._error(f"expected workflow item, got {self._describe(tok)}", tok)
        self._expect_op("}")
        return nodes.WorkflowDecl(
            name=name,
            inputs=tuple(inputs),
            items=tuple(items),
            line=kw.line,
            col=kw.col,
        )

    def _inputs_list(self) -> list[nodes.InputDecl]:
        self._expect_keyword("input")
        self._expect_op(":")
        out = [self._input_decl()]
        while self._list_continues(("IDENT",)):
            self._advance()
            out.append(self._input_decl())
        return out

    def _input_decl(self) -> nodes.InputDecl:
        tok = self._expect_ident()
        self._expect_op("(")
        type_name = self._type_name()
        self._expect_op(")")
        return nodes.InputDecl(
            name=tok.value, type_name=type_name, line=tok.line, col=tok.col
        )

    def _output_decl(self) -> nodes.OutputDecl:
        kw = self._expect_keyword("output")
        self._expect_op(":")
        return nodes.OutputDecl(expr=self._expression(), line=kw.line, col=kw.col)

    # --- steps / forks / gates ---------------------------------------------

    def _step_decl(self) -> nodes.StepDecl:
        kw = self._expect_keyword("step")
        name = self._expect_ident().value
        return self._step_body(name=name, line=kw.line, col=kw.col)

    def _step_body(self, name: str, line: int, col: int) -> nodes.StepDecl:
        self._expect_op("{")
        agent: str | None = None
        prompt: str | None = None
        yields: nodes.YieldSpec | None = None
        requires: list[str] = []
        retry: nodes.RetrySpec | None = None
        timeout: nodes.TimeoutSpec | None = None
        validate: str | None = None
        seen: set[str] = set()
        while not self._at_op("}"):
            if not self._at_field_start():
                tok = self._peek()
                raise self._error(f"expected step field, got {self._describe(tok)}", tok)
            field_tok = self._advance()
            self._expect_op(":")
            fname = field_tok.value
            if fname in seen:
                raise self._error(f"duplicate step field {fname!r}", field_tok)
            seen.add(fname)
            if fname == "agent":
                agent = self._expect_ident().value
            elif fname == "prompt":
                prompt = self._string_value("prompt")
            elif fname == "yields":
                yields = self._yields_spec()
            elif fname == "requires":
                requires = self._requires_list()
            elif fname == "retry":
                retry = self._retry_spec()
            elif fname == "timeout":
                timeout = self._timeout_spec()
            elif fname == "validate":
                validate = self._expect_ident().value
            else:
                raise self._error(f"unknown step field {fname!r}", field_tok)
            self._skip_field_comma()
        self._expect_op("}")
        return nodes.StepDecl(
            name=name,
            agent=agent,
            prompt=prompt,
            yields=yields,
            requires=tuple(requires),
            retry=retry,
            timeout=timeout,
            validate=validate,
            line=line,
            col=col,
        )

    def _yields_spec(self) -> nodes.YieldSpec:
        name_tok = self._expect_ident()
        self._expect_op("(")
        type_name = self._type_name()
        self._expect_op(")")
        return nodes.YieldSpec(name=name_tok.value, type_name=type_name)

    def _requires_list(self) -> list[str]:
        out = [self._expect_ident().value]
        while self._list_continues(("IDENT",)):
            self._advance()
            out.append(self._expect_ident().value)
        return out

    def _retry_spec(self) -> nodes.RetrySpec:
        count = self._int_value("retry count")
        backoff: str | None = None
        tok = self._peek()
        if tok.kind in ("IDENT", "KEYWORD") and tok.value == "backoff":
            self._advance()
            mode_tok = self._peek()
            if mode_tok.kind != "IDENT" or mode_tok.value not in _BACKOFF_MODES:
                raise self._error(
                    "expected backoff mode (linear/exponential), "
                    f"got {self._describe(mode_tok)}",
                    mode_tok,
                )
            self._advance()
            backoff = mode_tok.value
        return nodes.RetrySpec(count=count, backoff=backoff)

    def _timeout_spec(self) -> nodes.TimeoutSpec:
        tok = self._peek()
        if tok.kind != "NUMBER":
            raise self._error(f"expected timeout seconds, got {self._describe(tok)}", tok)
        self._advance()
        unit_tok = self._peek()
        if unit_tok.kind != "IDENT" or unit_tok.value != "seconds":
            raise self._error(
                f"expected 'seconds' after timeout, got {self._describe(unit_tok)}",
                unit_tok,
            )
        self._advance()
        return nodes.TimeoutSpec(seconds=tok.value)

    def _fork_decl(self) -> nodes.ForkDecl:
        kw = self._expect_keyword("fork")
        self._expect_op("{")
        branches: list[nodes.BranchDecl] = []
        while self._at_keyword("branch"):
            bkw = self._advance()
            bname = self._expect_ident().value
            step = self._step_body(name=bname, line=bkw.line, col=bkw.col)
            branches.append(
                nodes.BranchDecl(name=bname, step=step, line=bkw.line, col=bkw.col)
            )
        if not branches:
            raise self._error("fork requires at least one branch", kw)
        self._expect_op("}")
        return nodes.ForkDecl(branches=tuple(branches), line=kw.line, col=kw.col)

    def _gate_decl(self) -> nodes.GateDecl:
        kw = self._expect_keyword("gate")
        name = self._expect_ident().value
        condition: nodes.Expr | None = None
        if self._at_keyword("when"):
            self._advance()
            condition = self._expression()
        return nodes.GateDecl(name=name, condition=condition, line=kw.line, col=kw.col)

    # --- schema --------------------------------------------------------------

    def _schema_decl(self) -> nodes.SchemaDecl:
        kw = self._expect_keyword("schema")
        name = self._expect_ident().value
        self._expect_op("{")
        fields: list[nodes.SchemaField] = []
        seen: set[str] = set()
        while not self._at_op("}"):
            ftok = self._expect_ident()
            if ftok.value in seen:
                raise self._error(f"duplicate schema field {ftok.value!r}", ftok)
            seen.add(ftok.value)
            self._expect_op(":")
            type_name = self._type_name()
            fields.append(
                nodes.SchemaField(
                    name=ftok.value, type_name=type_name, line=ftok.line, col=ftok.col
                )
            )
            self._skip_field_comma()
        self._expect_op("}")
        if not fields:
            raise self._error(f"schema {name!r} requires at least one field", kw)
        return nodes.SchemaDecl(
            name=name, fields=tuple(fields), line=kw.line, col=kw.col
        )

    # --- expressions -----------------------------------------------------------

    def _expression(self) -> nodes.Expr:
        left = self._primary()
        tok = self._peek()
        if tok.kind == "OP" and tok.value in _CMP_OPS:
            self._advance()
            right = self._primary()
            return nodes.Comparison(left=left, op=tok.value, right=right)
        return left

    def _primary(self) -> nodes.Expr:
        tok = self._peek()
        if tok.kind in ("NUMBER", "STRING"):
            self._advance()
            return nodes.Literal(value=tok.value)
        if tok.kind == "KEYWORD" and tok.value in ("true", "false"):
            self._advance()
            return nodes.Literal(value=tok.value == "true")
        if tok.kind == "IDENT":
            parts = [self._advance().value]
            while self._at_op("."):
                self._advance()
                parts.append(self._expect_ident().value)
            return nodes.Reference(parts=tuple(parts))
        raise self._error(f"expected expression, got {self._describe(tok)}", tok)


def parse(source: str) -> nodes.Program:
    """Parse .future source text into a Program AST."""
    return Parser(lx.tokenize(source)).parse_program()
