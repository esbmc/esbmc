c = 0


def nx() -> int:
    global c
    c += 1
    return c


d = {i: nx() for i in range(1)}
assert d[0] == 1
assert d[0] == 2
