from collections import Counter


def f() -> int:
    c = Counter()
    s = {"a", "b"}
    for x in s:
        c[x] += 1
    return c["a"] + c["b"]


assert f() == 3
