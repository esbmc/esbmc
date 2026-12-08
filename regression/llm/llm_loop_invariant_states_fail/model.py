#!/usr/bin/env python3
"""Scripted stand-in for a language model that needs the refuting states."""
import re
import sys

prompt = sys.stdin.read()
shown_entry = re.search(r"`x == 1` does not hold [^\n]*with `[^`]*\bx = 0u?(?!\d)", prompt)
shown_step = re.search(r"`x == 0` is not preserved [^\n]*from `[^`]*\bi = \d+u?, n = \d+u?, x = 0u?`", prompt)
if prompt.count("\nuser: ") == 1:
    print("<invariants>\nmain L1: x == 1\nmain L1: x == 0\n</invariants>")
elif shown_entry and shown_step:
    print("<invariants>\nmain L1: x == 2 * i\nmain L1: i <= n\n</invariants>")
else:
    print("<invariants>\n</invariants>")
