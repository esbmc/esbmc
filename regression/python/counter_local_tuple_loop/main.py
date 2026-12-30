from collections import Counter


def f() -> int:
    c = Counter()
    t = (1, 2)
    for x in t:
        c[x] += 1
    return c[1]


assert f() == 1
