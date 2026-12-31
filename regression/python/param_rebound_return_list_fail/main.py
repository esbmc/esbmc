def wrap(axis):
    axis = [axis]
    return axis


r = wrap(1)
assert r[0] == 2
