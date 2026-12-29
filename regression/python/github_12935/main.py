def f(s: str) -> bool:
    g = lambda a: a != "ab"
    return g(s)


assert not f("ab")
assert f("cd")


def h(s: str, t: str) -> bool:
    k = lambda a, b: a == b
    return k(s, t)


assert h("x", "x")
assert not h("x", "y")
