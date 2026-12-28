import numpy as np

# NumPy before 2.5 multiplies each row of vh by sign(w), a zero row for a zero
# eigenvalue. Later versions use copysign, so the assertion holds there.
a = np.array([[1.0, 0.0], [0.0, 0.0]])
u, s, vh = np.linalg.svd(a, hermitian=True)
assert abs(vh[1][1]) == 1.0
