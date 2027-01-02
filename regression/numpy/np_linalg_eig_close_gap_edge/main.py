import numpy as np

# Eigenvalues 1, 1.000029 and 4: the gap is just above where dense_spectrum
# stops bounding eigenvectors, so every column keeps its boxed unit vector.
a = np.array([[1.0000145, 0.0000145, 0.0], [0.0000145, 1.0000145, 0.0], [0.0, 0.0, 4.0]])
w, v = np.linalg.eig(a)
for k in range(3):
    if abs(w[k].real - 4.0) < 1e-3:
        assert abs(abs(v[2][k].real) - 1.0) < 1e-6
