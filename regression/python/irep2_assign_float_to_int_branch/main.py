def f(b: bool) -> float:
    x = 1
    if b:
        x = 2.5
    return x


assert f(True) == 2.5
