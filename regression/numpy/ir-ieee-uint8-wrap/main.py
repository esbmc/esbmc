import numpy as np

a = np.array([200, 201], dtype=np.uint8)
b = np.array([100, 100], dtype=np.uint8)
c = np.add(a, b)
assert c[0] == 44
assert c[1] == 45
