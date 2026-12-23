# A signed and an unsigned arm join as the signed type.
import numpy as np

a = np.array([200, 100], dtype=np.uint8)
b = np.array([-1, -2], dtype=np.int64)
c = nondet_bool()
assert (a[0] if c else b[0]) == 1
