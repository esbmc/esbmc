import numpy as np

a = np.array([1.0, 2.0])
c = np.array([1, 2])
try:
    a += np.array([0.5, 0.5])
    c += np.array([3, 4])
    assert c[1] != 6
except TypeError:
    pass
