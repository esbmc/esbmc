import numpy as np

a = np.array([0.1 + 0.2j, 3 + 4j], dtype=np.complex64)
z = a[0]
# Holds only if 0.1 + 0.2j is not rounded to the complex64 width.
assert z != 0.1 + 0.2j
