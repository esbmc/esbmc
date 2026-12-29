c = 0


def t() -> int:
    global c
    c += 1
    return c


y = [t()][0]
assert c == 2
