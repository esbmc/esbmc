import numpy as np

m = np.array([[3.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
assert np.linalg.norm(m, ord="nuc") == 6.0
