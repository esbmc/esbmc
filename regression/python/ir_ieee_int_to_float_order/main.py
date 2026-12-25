# g() runs before n is read and converted.
big = 2**400
n = big * big * big


def g() -> float:
    global n
    n = 1
    return 1.0


y = g() + n * 0.5
assert y == 1.5
