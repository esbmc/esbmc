import numpy as np


def put(c: list):
    c[0] = 9


a = np.array([1, 2, 3, 4])
v = a[1:]
put(v)
assert a[1] == 2
