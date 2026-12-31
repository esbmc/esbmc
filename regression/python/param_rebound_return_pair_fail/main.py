def pair(axis):
    axis = (axis, axis)
    return axis


t = pair(2)
assert t[1] == 3
