import numpy as np

a = np.array([[1.0, 0.0], [0.0, 0.0]])
u, s, vh = np.linalg.svd(a, hermitian=True)
assert s[0] == 1.0 and s[1] == 0.0
assert u[0][0] * vh[0][0] == 1.0 and abs(u[1][1]) == 1.0
assert vh[1][0] == 0.0 and abs(vh[1][1]) <= 1.0
