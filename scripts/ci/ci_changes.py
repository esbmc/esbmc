#!/usr/bin/env python3
"""Decide which PR jobs the changed paths, one per line on stdin, can affect.

Prints `code=` and `rust=` lines for GITHUB_OUTPUT. A path not listed here
counts as affecting everything.
"""

import re
import sys

_DOCS = re.compile(r"^(docs|website)/|\.md$")
_NOT_RUST = re.compile(r"^(src/(python-frontend|solidity-frontend|jimple-frontend|"
                       r"clang-cpp-frontend|cpp|goto2lean)/|unit/|"
                       r"regression/(?!rust-frontend/|testing_tool\.py$))")


def affected(paths):
    """Return which of the heavy job groups must run."""
    if not paths:
        return {"code": True, "rust": True}
    code = [path for path in paths if not _DOCS.search(path)]
    return {"code": bool(code), "rust": any(not _NOT_RUST.search(path) for path in code)}


def main():
    """Read the paths and print the outputs."""
    for name, run in affected(sys.stdin.read().splitlines()).items():
        print(f"{name}={str(run).lower()}")


if __name__ == "__main__":
    main()
