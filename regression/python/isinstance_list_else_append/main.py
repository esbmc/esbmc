def g(xs):
    out = []
    for x in xs:
        if isinstance(x, list):
            out.extend(x)
        else:
            out.append(x)
    return out


def h(xs):
    out = []
    for x in xs:
        if not isinstance(x, list):
            out.append(x)
        else:
            out.extend(x)
    return out


assert g([[(1, 2)]]) == [(1, 2)]
assert h([[(1, 2)], [(3, 4)]]) == [(1, 2), (3, 4)]
