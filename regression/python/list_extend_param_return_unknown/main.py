def g(xs):
    out = []
    out.extend(xs)
    return out


r = g([(1, 2)])
assert r[0] == (1, 2)
