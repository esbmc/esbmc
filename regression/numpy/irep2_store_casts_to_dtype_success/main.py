import numpy as np

a = np.array([1, 2, 3])
a[0] = 2.75
assert a[0] == 2
f = np.array([1.5, 2.5])
f[1] = 4
assert f[1] == 4.0
b = np.array([1, 2], dtype=np.int16)
b[1] = a[2]
assert b[1] == 3
