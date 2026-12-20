#!/usr/bin/env python3
"""Scripted stand-in for a language model: lemmas for the PDR CTI."""
import sys

prompt = sys.stdin.read()
if "PDR model checker is stuck" in prompt:
    print("<invariants>\nmain L1: x + y == i\nmain L1: i <= n\n</invariants>")
else:
    print("<invariants>\n</invariants>")
