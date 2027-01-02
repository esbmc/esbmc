t = (1, 2)
first = t[0]
t += (3, 4)
assert t == (1, 2, 3, 4)
assert len(t) == 4
assert t[3] == 4
assert first == 1


def grow() -> int:
    u = (5, )
    u += (6, 7)
    return u[2]


assert grow() == 7
