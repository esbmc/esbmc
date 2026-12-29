def f(t: list, a: int, b: int, s: int) -> list:
    return t[a:b:s]


assert len(f([1, 2, 3, 4, 5], 3, 0, -1)) == 4
