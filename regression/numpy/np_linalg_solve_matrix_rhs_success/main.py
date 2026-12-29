import numpy as np

a = np.array([[2.0, 0.0], [0.0, 4.0]])
b = np.array([[2.0, 4.0], [8.0, 12.0]])
x = np.linalg.solve(a, b)
assert len(x) == 2 and len(x[0]) == 2
assert x[0][0] == 1.0 and x[0][1] == 2.0
assert x[1][0] == 2.0 and x[1][1] == 3.0
