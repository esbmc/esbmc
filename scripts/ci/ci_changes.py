#!/usr/bin/env python3
"""Decide which PR jobs the changed paths, one per line on stdin, can affect.

Prints `code=`, `build=`, `rust=` and `scope=` lines for GITHUB_OUTPUT. A path not
listed here counts as affecting everything.
"""

import re
import sys

_DOCS = re.compile(r"^(docs|website)/|\.md$")
_NOT_RUST = re.compile(r"^(src/(python-frontend|solidity-frontend|jimple-frontend|"
                       r"clang-cpp-frontend|cpp|goto2lean)/|unit/(?!rust-frontend/)|"
                       r"regression/(?!rust-frontend/|testing_tool\.py$))")
_PYTHON = re.compile(r"^(src/python-frontend|unit/python-frontend|"
                     r"regression/(python|python-intensive|python-coverage|python-contracts|"
                     r"numpy|quixbugs|humaneval|mopsa|consensus|ai-generated-code|typeevalpy))/")
# Only the Rust job builds this frontend.
_RUST_ONLY = re.compile(r"^(src|regression|unit)/rust-frontend/")


def affected(paths):
    """Return which of the heavy job groups must run, and the regression scope."""
    if not paths:
        return {"code": True, "build": True, "rust": True, "scope": "all"}
    code = [path for path in paths if not _DOCS.search(path)]
    scope = "all"
    if code and all(_PYTHON.search(path) for path in code):
        scope = "python"
    elif code and all(_RUST_ONLY.search(path) for path in code):
        scope = "rust"
    return {
        "code": bool(code),
        "build": bool(code) and scope != "rust",
        "rust": any(not _NOT_RUST.search(path) for path in code),
        "scope": scope
    }


def main():
    """Read the paths and print the outputs."""
    for name, run in affected(sys.stdin.read().splitlines()).items():
        print(f"{name}={str(run).lower()}")


if __name__ == "__main__":
    main()
