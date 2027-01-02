import numpy as np

a = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0]])
u, s, vh = np.linalg.svd(a)
assert abs(s[0] - 2.0) < 1e-9 and abs(s[2] - 2.0) < 1e-9
assert abs(a[2][0] * vh[1][0] + a[2][1] * vh[1][1] + a[2][2] * vh[1][2] - s[1] * u[2][1]) < 1e-9
