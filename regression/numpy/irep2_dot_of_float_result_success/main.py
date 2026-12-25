import numpy as np

a = np.array([[1.5, 1.0], [0.0, 1.0]])
b = np.array([[1.0, 0.0], [0.0, 1.0]])
c = np.dot(a, b)
d = np.dot(c, b)
assert d[0][0] == 1.5
