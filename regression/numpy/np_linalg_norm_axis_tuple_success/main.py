import numpy as np

m = np.array([[3.0, 4.0], [0.0, 0.0]])
assert abs(np.linalg.norm(m, axis=(0, 1)) - 5.0) < 1e-9
r = np.linalg.norm(m, ord="nuc", axis=(1, 0), keepdims=True)
assert len(r) == 1 and len(r[0]) == 1 and abs(r[0][0] - 5.0) < 1e-9
assert np.linalg.norm(m, ord=1, axis=(1, 0)) == 7.0
assert np.linalg.norm(m, ord=-1, axis=(-1, -2)) == 0.0
c = np.linalg.norm(m, axis=(0,))
assert c[0] == 3.0 and c[1] == 4.0
