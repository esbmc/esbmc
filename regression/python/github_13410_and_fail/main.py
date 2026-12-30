n = 0


def t() -> int:
    global n
    n += 1
    return n


b = n > 0 and len([t() for i in range(1)]) > 0
assert n == 1
