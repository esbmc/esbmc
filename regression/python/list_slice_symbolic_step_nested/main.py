def f(t: list, s: int) -> list:
    return t[::s]


r = f([[1], [2, 3], [4]], 2)
assert r[1][0] == 4
assert len(r[0]) == 1
