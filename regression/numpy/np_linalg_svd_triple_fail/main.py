import numpy as np

# The singular value 2 is triple: NumPy 2.5.5 returns vh[0] = [-1, 0, 0],
# and any orthonormal basis of the space, the same in U and in Vh, may take
# its place.
a = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0]])
u, s, vh = np.linalg.svd(a)
assert vh[0][0] > 0.0
