import numpy as np

a = np.array([3 + 4j], dtype=np.complex64)
assert a[0].conjugate() == 3 - 4j
