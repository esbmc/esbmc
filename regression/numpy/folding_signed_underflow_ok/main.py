import numpy as np

# -128 is int8's minimum: in range, so no underflow.
x = np.subtract(-127, 1, dtype=np.int8)
assert x == -128
