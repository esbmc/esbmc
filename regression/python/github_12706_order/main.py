# Issue #12706: the check reads n after g() rebinds it.
n = 40


def g() -> int:
    global n
    n = 3
    return 0


x = g() + 3 ** n
assert x == 27
