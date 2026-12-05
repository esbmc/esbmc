import numpy as np

# Eigenvalues 1, 1.0001 and 4: a gap dense_spectrum still bounds, so the
# isolated eigenvalue keeps its boxed unit vector.
a = np.array([[1.00005, 0.00005, 0.0], [0.00005, 1.00005, 0.0], [0.0, 0.0, 4.0]])
w, v = np.linalg.eig(a)
for k in range(3):
    if abs(w[k].real - 4.0) < 1e-3:
        assert abs(abs(v[2][k].real) - 1.0) < 1e-6
