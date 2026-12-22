def g(axis):
    axis = [axis, axis + 1]
    total = 0
    for a in axis:
        total += a
    return total


assert g(3) == 6
