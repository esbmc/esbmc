import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 7.0], [1.0, -3.0]])
    np.linalg.svd(a, hermitian=True, full_matrices=False)
