import numpy as np

a = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]])
w, v = np.linalg.eig(a)
assert abs(w[0].real * w[1].real * w[2].real - 4.0) < 1e-6
if abs(w[1].real - 1.0) < 1e-3:
    assert v[0][1].real < 0.5 or v[1][1].real < 0.5 or v[2][1].real < 0.5
