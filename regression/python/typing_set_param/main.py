from typing import FrozenSet, Set


def f(s: Set[int]) -> bool:
    return 2 in s


def g(s: Set[str]) -> bool:
    return 'a' in s


def h(s: FrozenSet[int]) -> int:
    return len(s)


def mk() -> Set[int]:
    return {1, 2}


x: Set[int] = {1, 2}
y: set[int] = {3}
assert f({1, 2})
assert not f({1, 3})
assert g({'a'})
assert h(frozenset({1, 2})) == 2
assert len(mk()) == 2
assert 1 in x and 3 in y
x.add(5)
assert 5 in x
