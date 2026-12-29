import numpy as np

a = np.array([[2.0, 7.0], [1.0, -3.0]])
u, s, vh = np.linalg.svd(a, hermitian=True, full_matrices=False)

assert u.shape == (2, 2) and s.shape == (2,) and vh.shape == (2, 2)
assert s[0] >= s[1] and s[1] >= 0.0
r01 = u[0][0] * s[0] * vh[0][1] + u[0][1] * s[1] * vh[1][1]
assert abs(r01 - 1.0) < 1e-9

u_full, s_full, vh_full = np.linalg.svd(a, hermitian=True)
assert u_full.shape == (2, 2) and s_full.shape == (2,) and vh_full.shape == (2, 2)
