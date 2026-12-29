import numpy as np


def total(a):
    s = 0
    s += a[0]
    return s


x = np.array([1, 2])
assert total(x) == 1
y = np.array([5, 6], dtype=np.int32)
assert total(y.copy()) == 5
