import numpy as np

u, s, vh = np.linalg.svd(np.array([[-1.0, 5.0], [0.0, 1.0]]), hermitian=True)
assert abs(s[0] - 1.0) < 1e-9 and abs(s[1] - 1.0) < 1e-9
assert abs(u[0][0]) <= 1.0 + 1e-9 and abs(vh[1][1]) <= 1.0 + 1e-9
