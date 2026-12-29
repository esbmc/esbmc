import numpy as np

w, v = np.linalg.eig(np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 5.0]]))
assert w[0] == 2.0 and w[1] == 2.0 and w[2] == 5.0
assert v[0][0] == 1.0 and v[1][1] == 1.0 and v[0][1] == 0.0
w0, v0 = np.linalg.eig(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
assert w0[0] == 0.0 and v0[2][2] == 1.0
