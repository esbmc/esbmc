n = 0


def f() -> int:
    global n
    n = n + 1
    return 0


x = 0
v = x or f()
assert n == 2
