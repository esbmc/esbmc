import numpy as np

m = np.array([[3.0, 4.0], [0.0, 0.0]])
np.linalg.norm(m, axis=(0, 1, 1))
