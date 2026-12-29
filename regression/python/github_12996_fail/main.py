def t() -> int:
    return 2


g = lambda a: a
assert str(g(t())) == "2.0"
