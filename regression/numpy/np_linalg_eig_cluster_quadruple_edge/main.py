import numpy as np

a = np.array([[2.0, 1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 1.0, 1.0, 1.0], [1.0, 1.0, 2.0, 1.0, 1.0],
              [1.0, 1.0, 1.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0, 2.0]])
w, v = np.linalg.eig(a)
assert abs(w[0].real + w[1].real + w[2].real + w[3].real + w[4].real - 10.0) < 1e-6
