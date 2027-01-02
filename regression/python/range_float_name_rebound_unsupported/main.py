def f(c: bool) -> int:
    x = 3
    if c:
        x = 2.5
    n = 0
    for i in range(x):
        n += 1
    return n


assert f(False) == 3
