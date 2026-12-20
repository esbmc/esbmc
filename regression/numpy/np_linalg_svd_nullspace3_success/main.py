import numpy as np

a = np.array([[0.0, 0.0, 3.0, 4.0]])
u, s, vh = np.linalg.svd(a)
assert vh.shape == (4, 4)
assert abs(u[0][0] * s[0] * vh[0][3] - 4.0) < 1e-9
assert abs(a[0][0] * vh[2][0] + a[0][1] * vh[2][1] + a[0][2] * vh[2][2] + a[0][3] * vh[2][3]) < 1e-9
