# tolist() of a float32 array gives Python floats, not ints.
import numpy as np

a = np.array([1.5, 2.5], dtype=np.float32)
xs = a.tolist()
assert xs[0] == 1.5
