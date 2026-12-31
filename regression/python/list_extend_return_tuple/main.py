def g(xs):
    out = []
    for x in xs:
        out.extend(x)
    return out


r = g([[(1, 2), (3, 4)], [(5, 6)]])
assert len(r) == 3
assert r[0] == (1, 2)
a, b = r[2]
assert a == 5 and b == 6
