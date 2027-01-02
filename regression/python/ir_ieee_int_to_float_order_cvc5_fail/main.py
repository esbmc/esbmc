# g() runs before n is read and converted.
big = 2**400
n = 1


def g() -> float:
    global n
    n = big * big * big
    return 1.0


y = g() + n * 0.5
assert y > 0.0
