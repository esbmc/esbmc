from typing import FrozenSet


def has(s: FrozenSet, x: int) -> bool:
    return x in s


assert has(frozenset([5]), 6)
