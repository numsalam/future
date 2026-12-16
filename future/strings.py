"""String interpolation scanning, shared by checker and interpreter.

SPEC.md §5: prompts interpolate {reference} against the workflow context.
The scanner is strict — brace content that is not a well-formed reference
is reported as malformed. Deny-by-default applies to strings too: a typo'd
{token} never silently ships inside a prompt.
"""

from __future__ import annotations

import re

_REF = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def scan_interpolations(text: str) -> tuple[list[str], list[str]]:
    """Split a string into (valid references, malformed brace contents).

    Raises nothing; callers decide how to report. An unterminated brace
    surfaces as one malformed entry containing the trailing text.
    """
    refs: list[str] = []
    bad: list[str] = []
    pos = 0
    while pos < len(text):
        brace = text.find("{", pos)
        if brace == -1:
            break
        end = text.find("}", brace + 1)
        if end == -1:
            bad.append(text[brace + 1 :])
            break
        content = text[brace + 1 : end]
        if _REF.fullmatch(content):
            refs.append(content)
        else:
            bad.append(content)
        pos = end + 1
    return refs, bad
