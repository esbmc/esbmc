import numpy as np

a = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]])
w, v = np.linalg.eig(a)
d = v[0][0].real * v[0][2].real + v[1][0].real * v[1][2].real + v[2][0].real * v[2][2].real
assert abs(w[0].real - 1.0) > 1e-6 or abs(w[2].real - 1.0) > 1e-6 or abs(d) < 1e-9
