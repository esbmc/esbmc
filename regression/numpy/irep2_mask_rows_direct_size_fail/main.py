import numpy as np

keep = nondet_bool()
grid = np.array([[1, 2], [3, 4], [5, 6]])
mask = np.array([keep, True, True])
assert grid[mask].size != 4
