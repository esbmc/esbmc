import numpy as np

b: bool = True
a = np.array([100, 2], dtype=np.int8)
x = a[0]
y = b + x
assert y == 101
