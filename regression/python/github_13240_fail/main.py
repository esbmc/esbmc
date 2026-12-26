# #13240: divmod() reads its dividend before a call in its divisor rebinds it.
n = 7


def t() -> int:
    global n
    n += 1
    return n - 6


q, r = divmod(n, t() + 0)
assert q == 4
