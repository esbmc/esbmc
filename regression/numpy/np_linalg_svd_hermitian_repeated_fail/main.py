import numpy as np

# NumPy 2.5.5 returns u = [[0, 1], [1, 0]]: eigh sorts the eigenvalues
# ascending and svd reverses them, repeated or not.
u, s, vh = np.linalg.svd(np.array([[2.0, 0.0], [0.0, 2.0]]), hermitian=True)
assert abs(u[0][0]) > 0.5
