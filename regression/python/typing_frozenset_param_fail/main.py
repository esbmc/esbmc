from typing import FrozenSet


def f(s: FrozenSet[int]) -> int:
    return len(s)


assert f(frozenset({1, 2})) == 3
