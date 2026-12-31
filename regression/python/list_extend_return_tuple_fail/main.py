def g(xs):
    out = []
    for x in xs:
        out.extend(x)
    return out


r = g([[(1, 2)]])
assert r[0] == (1, 3)
