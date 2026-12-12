n = 0


def f() -> int:
    global n
    n = n + 1
    return 3


def g(a: int) -> object:
    return a and f()


assert g(0) == 0
assert n == 1
