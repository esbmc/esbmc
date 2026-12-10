import numpy as np

a = np.array([[2.5, 0.5, -0.5], [-1.5, 3.5, 1.5], [-1.0, 2.0, 3.0]])
w, v = np.linalg.eig(a)
for k in range(3):
    if abs(w[k].real - 2.0) < 1e-3:
        assert abs(v[0][k].real + v[2][k].real) < 1e-3
