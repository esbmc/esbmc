def t() -> int:
    return 2


def v() -> float:
    return 1.5


g = lambda a: a
h = lambda a: a + 1
assert str(g(t())) == "2"
assert isinstance(g(t()), int)
assert h(t()) == 3
k = lambda a: a * 2
assert k(v()) == 3.0
assert isinstance(k(v()), float)


def f() -> None:
    p = lambda a: a
    assert str(p(t())) == "2"


f()
