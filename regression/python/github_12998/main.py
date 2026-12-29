from typing import Callable


def same(a: str, b: int) -> bool:
    return a == "ab"


def get() -> Callable[[str, int], bool]:
    return same


def apply(fn: Callable[[str], bool], s: str) -> bool:
    return fn(s)


def is_x(a: str) -> bool:
    return a == "x"


s = "ab"
assert get()(s, 1)
assert not get()("cd", 1)
assert get()("ab", 2)
f = get()
assert f(s, 3)
assert apply(is_x, "x")
assert not apply(is_x, "y")
t = "x"
assert apply(is_x, t)
