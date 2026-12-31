import numpy as np

a = np.array([1, 2], dtype=np.int16)
b = np.array([3, 200], dtype=np.uint8)
a += b
assert a[0] == 4
assert a[1] == 202
