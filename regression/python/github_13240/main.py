# #13240: divmod() reads its dividend before a call in its divisor rebinds it.
n = 7


def t() -> int:
    global n
    n += 1
    return n - 6


q, r = divmod(n, t() + 0)
assert q == 3 and r == 1

m = 7


def u() -> int:
    global m
    m = 9
    return 2


q2, r2 = divmod(m, u())
assert q2 == 3 and r2 == 1
