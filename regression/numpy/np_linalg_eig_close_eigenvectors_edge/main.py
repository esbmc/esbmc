import numpy as np

# 1 and 1.0001 are distinct but too close for eig's separated route; their
# eigenvectors stay near e1, and 3's is the unit vector e3.
a = np.array([[1.0, 1.0, 0.0], [0.0, 1.0001, 0.0], [0.0, 1.0, 3.0]])
w, v = np.linalg.eig(a)
for k in range(3):
    if abs(w[k].real - 3.0) > 0.5:
        assert abs(v[1][k].real) < 1e-3 and abs(v[2][k].real) < 1e-3
    else:
        assert abs(v[2][k].real) > 0.99 and abs(v[0][k].real) < 1e-3
