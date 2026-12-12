import numpy as np

m = np.array([[1.0, 2.0], [2.0, 4.0]])
assert np.linalg.norm(m, -2) == 0.0
