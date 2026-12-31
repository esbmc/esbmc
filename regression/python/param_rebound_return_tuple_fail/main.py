def normalize(axis, ndim):
    if type(axis) not in (tuple, list):
        axis = [axis]
    shifted = [a + ndim if a < 0 else a for a in axis]
    axis = tuple(shifted)
    return axis


t = normalize(-1, 3)
assert t[0] == 3
