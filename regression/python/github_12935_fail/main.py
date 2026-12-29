def f(s: str) -> bool:
    g = lambda a: a != "ab"
    return g(s)


assert f("ab")
