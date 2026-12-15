import numpy as np

a = np.array([[1.0, 9.0], [2.0, -3.0]])
s = np.linalg.svd(a, compute_uv=False, hermitian=True)
assert abs(s[0] - 3.8284271247461903) < 1e-9
assert abs(s[1] - 1.8284271247461903) < 1e-9
