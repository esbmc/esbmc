n = 0


def t() -> int:
    global n
    n += 1
    return n


def f(a: int | None = None, b: int | None = None) -> int:
    r = 0
    if a is not None:
        r += a
    if b is not None:
        r += b * 10
    return r


# b is 1, so f returns 10.
assert f(b=t()) == 1
