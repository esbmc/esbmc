from collections import Counter


def f() -> int:
    c = Counter([1, 2, 1])
    w = Counter("hello")
    return c[1] + w["l"] + w["z"]


assert f() == 4
