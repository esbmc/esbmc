import numpy as np

x = nondet_float()
s = np.linalg.svd(np.array([[1.0, x], [0.0, 2.0]]), compute_uv=False, hermitian=True)
assert abs(s[0] - 2.0) < 1e-9 and abs(s[1] - 1.0) < 1e-9
t = np.linalg.svd(np.array([[1.0, 0.0], [x, 2.0]]), compute_uv=False, hermitian=True)
