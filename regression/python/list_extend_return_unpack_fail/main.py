def g(xs):
    out = []
    for x in xs:
        out.extend(x)
    return out


r = g([[(1, 2), (3, 4)], [(5, 6)]])
a, b = r[2]
assert b == 7
