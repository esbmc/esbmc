import numpy as np

a = np.array([10, 20, 30])
idx = [0, 2]
b = a[idx]
assert b[1] == 20
