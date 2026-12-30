def f(t: list, s: int) -> list:
    return t[::s]


assert f([1, 2, 3, 4], 2) == [1, 3]
assert f([1, 2, 3, 4], -1) == [4, 3, 2, 1]
assert f([1, 2, 3, 4], -3) == [4, 1]
