import numpy as np

# The singular values are 3, 2 and 0. NumPy before 2.5 may return a zero row of
# vh for the last; later versions use copysign, so the assertion holds there.
a = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
u, s, vh = np.linalg.svd(a, hermitian=True)
assert vh[2][0] != 0
