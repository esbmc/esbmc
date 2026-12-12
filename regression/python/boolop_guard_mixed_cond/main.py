# Operands of different types plant a call, so each operand is bound to a
# temporary and guarded by its truth value cast to bool.
n = 0


def f() -> int:
    global n
    n = n + 1
    return 3


def g(a: int) -> object:
    return a and f()


def h(a: int) -> object:
    return a or f()


assert g(0) == 0
assert n == 0
assert g(2) == 3
assert n == 1
assert h(4) == 4
assert n == 1
assert h(0) == 3
assert n == 2
