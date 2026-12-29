def f(t: list, a: int, b: int, s: int) -> list:
    return t[a:b:s]


assert f([1, 2, 3, 4, 5], 3, 0, -1) == [4, 3, 2]
assert f([1, 2, 3, 4, 5], -1, -6, -2) == [5, 3, 1]
assert f([1, 2, 3, 4, 5], 1, 1, 1) == []
