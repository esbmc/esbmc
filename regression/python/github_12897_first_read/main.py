# What is read before the rebinding keeps the meaning of the first import: a
# decorator, an annotation, an exception, a function in a dict and a dict.
from dataclasses import dataclass
from typing import Callable
from one import D, Err, fact


@dataclass
class P:
    x: int


def apply(x: int) -> int:
    g: Callable[[int], int] = lambda y: y + 1
    return g(x)


caught = 0
try:
    raise Err("q")
except Exception:
    caught = 1

p = P(1)
table = {"a": fact}
r = (p.x, apply(1), caught, table["a"](3), D.get("z", 5))
from collections.abc import Callable
from two import D, Err, dataclass, fact

assert r == (1, 2, 1, 6, 5)
