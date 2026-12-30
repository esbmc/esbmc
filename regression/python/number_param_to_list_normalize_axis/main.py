import operator


def normalize_axis(axis, ndim):
    if not isinstance(axis, (tuple, list)):
        try:
            axis = [operator.index(axis)]
        except TypeError:
            pass
    return [a + ndim if a < 0 else a for a in axis]


assert normalize_axis(-1, 3) == [2]
assert normalize_axis(1, 3) == [1]
