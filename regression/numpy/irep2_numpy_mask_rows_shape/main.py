import numpy as np

keep = nondet_bool()
grid = np.array([[1, 2], [3, 4], [5, 6]])
mask = np.array([keep, True, True])
rows = grid[mask]
assert rows.ndim == 2
assert rows.shape[1] == 2
assert rows.shape[0] >= 2
assert rows.size == 2 * rows.shape[0]
