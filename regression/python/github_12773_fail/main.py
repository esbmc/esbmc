# An argument is read before a later argument's call runs (#12773).
n = 0


def t() -> int:
    global n
    n += 1
    return n


g = lambda a, b: a * 10 + b
assert g(n, t()) == 11
