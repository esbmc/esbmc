# A signed and an unsigned arm join as the signed type.
import numpy as np

a = np.array([200, 100], dtype=np.uint8)
b = np.array([-1, -2], dtype=np.int64)
c = nondet_bool()
assert (a[0] if c else b[0]) == (200 if c else -1)
assert (b[0] if c else a[0]) == (-1 if c else 200)
