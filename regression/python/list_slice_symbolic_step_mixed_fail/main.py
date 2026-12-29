def f(c: bool, s: int) -> list:
    t = [1, 2] if c else ["x", "y"]
    return t[::s]


assert f(True, -1) == [2, 1]
assert f(False, -1) == ["x", "y"]
