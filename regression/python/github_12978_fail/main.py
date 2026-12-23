c = 0


def t() -> int:
    global c
    c += 1
    return c


a = b = t()
assert c == 2
