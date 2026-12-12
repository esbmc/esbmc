import numpy as np

a = np.array([1], dtype=np.int8)
a[0] = 127
assert a[0] == 127
