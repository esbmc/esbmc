from enum import Enum


class E(Enum):
    A = 1
    B = 1
    C = 2


def name(e: E) -> str:
    return e.name


assert E.A == E.B
assert E.B.name == "A"
assert name(E.B) == "A"
assert E.B.value == 1
assert E.A != E.C
