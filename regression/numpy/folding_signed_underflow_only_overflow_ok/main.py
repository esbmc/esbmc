import numpy as np

# --signed-underflow-check is the below-minimum half only: wrapping above the
# maximum is not reported.
x = np.add(127, 1, dtype=np.int8)
assert x == -128
