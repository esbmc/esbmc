import numpy as np

# NumPy compares a float32 with a Python float in float32.
a = np.array([0.1, 2.5], dtype=np.float32)
assert a[0] == 0.1
assert 0.1 == a[0]
