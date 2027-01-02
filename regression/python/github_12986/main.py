def f(k: int) -> int:
    x = (v := k)
    if k > 0:
        f(k - 1)
    return v


assert f(3) == 3


def g(k: int) -> int:
    if (w := k) > 0:
        g(k - 1)
    return w


assert g(2) == 2
