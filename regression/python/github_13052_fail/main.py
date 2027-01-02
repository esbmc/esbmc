c = 0


def t() -> int:
    global c
    c += 1
    return c


class K:
    a = b = t()


assert c == 1
assert K.b == 2
