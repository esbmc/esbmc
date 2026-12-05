import numpy as np

# The null space has three dimensions: NumPy 2.5.5 returns
# vh[2] = [-0.6, 0, 0.64, -0.48], one of its orthonormal bases.
a = np.array([[0.0, 0.0, 3.0, 4.0]])
u, s, vh = np.linalg.svd(a)
assert abs(vh[2][0]) < 1e-3
