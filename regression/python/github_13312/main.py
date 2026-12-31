c = 0


def nx() -> int:
    global c
    c += 1
    return c


d = {i: nx() for i in range(1)}
assert d[0] == 1
assert c == 1

e = {i: nx() for i in [5, 6]}
assert e[5] == 2
assert e[6] == 3
assert c == 3

f = {i: nx() for i in range(4) if i % 2 == 0}
assert f[0] == 4
assert f[2] == 5
assert len(f) == 2
assert c == 5


def in_function(n: int) -> int:
    g = {i: nx() for i in range(n)}
    return len(g)


assert in_function(2) == 2
assert c == 7
