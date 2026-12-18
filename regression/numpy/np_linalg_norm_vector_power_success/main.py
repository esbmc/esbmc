import numpy as np

v = np.array([3.0, 4.0, 0.0])
assert abs(np.linalg.norm(v, 3) - 4.497941445275415) < 1e-9
assert np.linalg.norm(v, 0) == 2.0
assert np.linalg.norm(v, -2) == 0.0
w = np.array([2.0, 2.0])
assert abs(np.linalg.norm(w, -2) - 1.4142135623730951) < 1e-9
assert abs(np.linalg.norm(w, -1) - 1.0) < 1e-9
c = np.linalg.norm(np.array([[1.0, 2.0], [3.0, 4.0]]), 3, axis=0)
assert abs(c[0] - 3.0365889718756627) < 1e-9 and abs(c[1] - 4.160167646103808) < 1e-9
assert np.linalg.norm(np.array([0.0, 0.0]), 3) == 0.0
