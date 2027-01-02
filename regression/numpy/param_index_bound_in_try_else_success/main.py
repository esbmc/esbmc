import numpy as np


def f(a, k):
    # Assignments in try arms reach the converter unannotated.
    try:
        assert k > 0
    except AssertionError:
        i = 2
    else:
        i = 1
    return a[i]


x = np.array([1, 2, 3])
assert f(x, 1) == 2
