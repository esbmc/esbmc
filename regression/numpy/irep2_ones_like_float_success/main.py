import numpy as np

a = np.array([2.5, 0.5])
b = np.ones_like(a)
assert b[1] == 1.0
