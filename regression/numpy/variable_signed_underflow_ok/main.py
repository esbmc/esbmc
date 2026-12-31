import numpy as np

# -128 is int8's minimum: in range, so no underflow.
a = -127
x = np.subtract(a, 1, dtype=np.int8)
assert x == -128
