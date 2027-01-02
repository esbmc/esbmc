import numpy as np

k = nondet_int()
m = np.array([[3.0, 4.0], [0.0, 0.0]])
n = np.linalg.norm(m, axis=(k, 1))
