import numpy as np

a = np.array([[2.0, 7.0], [1.0, -3.0]])
u, s, vh = np.linalg.svd(a, hermitian=True, full_matrices=False)

r01 = u[0][0] * s[0] * vh[0][1] + u[0][1] * s[1] * vh[1][1]
assert abs(r01 - 7.0) < 1e-9
