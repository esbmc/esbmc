def f(k: int) -> int:
    x = (v := k)
    if k > 0:
        f(k - 1)
    return v


assert f(3) == 0
