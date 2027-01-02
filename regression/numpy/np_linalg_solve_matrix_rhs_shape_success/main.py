import numpy as np

a = np.array([[2.0, 0.0], [0.0, 4.0]])
b = np.array([[2.0, 4.0, 6.0]])
try:
    np.linalg.solve(a, b)
except ValueError:
    pass
else:
    assert False
