n = 0


def t() -> int:
    global n
    n += 1
    return n


x = 5 if n == 0 else len([t() for i in range(1)])
assert n == 1
