from typing import FrozenSet


def size(s: frozenset) -> int:
    return len(s)


def has(s: FrozenSet, x: int) -> bool:
    return x in s


def build() -> frozenset:
    return frozenset([3, 4])


t: frozenset = frozenset([1, 2, 2])
assert size(frozenset([1, 2])) == 2
assert size(t) == 2
assert has(frozenset([5]), 5)
assert not has(frozenset([5]), 6)
assert size(build()) == 2
