import numpy as np

m = np.array([[3.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
assert abs(np.linalg.norm(m, ord="nuc") - 5.0) < 1e-9
assert abs(np.linalg.norm(m, ord=-2) - 2.0) < 1e-9
assert abs(np.linalg.norm(m, ord=2) - 3.0) < 1e-9
