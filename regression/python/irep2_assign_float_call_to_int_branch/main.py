def half(n: int) -> float:
    return n / 2


def f(b: bool) -> float:
    x = 1
    if b:
        x = half(5)
    return x


assert f(True) == 2.5
