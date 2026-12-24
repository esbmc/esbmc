def f() -> int:
    n = 0
    y = str(n := n + 1)
    return n


assert f() == 2
