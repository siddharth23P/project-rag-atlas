#!/usr/bin/env python3
"""Resolve simple git conflict markers by keeping HEAD then unique THEIRS lines."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def resolve_block(head: str, theirs: str) -> str:
    head_lines = [ln for ln in head.splitlines() if ln.strip()]
    theirs_lines = [ln for ln in theirs.splitlines() if ln.strip()]
    out = head_lines[:]
    seen = set(head_lines)
    for ln in theirs_lines:
        if ln not in seen:
            out.append(ln)
            seen.add(ln)
    return "\n".join(out)


def resolve_file(text: str) -> str:
    pattern = re.compile(
        r"<<<<<<< HEAD\n(.*?)\n=======\n(.*?)\n>>>>>>> [^\n]+\n",
        re.DOTALL,
    )

    def repl(m: re.Match[str]) -> str:
        merged = resolve_block(m.group(1), m.group(2))
        return merged + "\n" if merged else ""

    out = pattern.sub(repl, text)
    if "<<<<<<<" in out:
        raise SystemExit("Unresolved conflict markers remain")
    return out


def main() -> None:
    for path in map(Path, sys.argv[1:]):
        resolved = resolve_file(path.read_text())
        path.write_text(resolved)
        print("resolved", path)


if __name__ == "__main__":
    main()