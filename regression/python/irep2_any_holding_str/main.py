from typing import Any


def text(x: Any, b: bool) -> str:
    return str(x) if b else "no"


def mark(x: Any, b: bool) -> str:
    y = x + "!"
    return y if b else "no"


b: bool = nondet_bool()
assert (text("hi", b) == "hi") == b
assert (mark("hi", b) == "hi!") == b
