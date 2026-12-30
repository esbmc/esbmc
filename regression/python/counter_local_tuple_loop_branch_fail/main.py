from collections import Counter


def f(flag: bool) -> int:
    c = Counter()
    t = (3, 3, 4)
    if flag:
        for x in t:
            c[x] += 1
    return c[3]


assert f(True) == 2
assert f(False) == 1
