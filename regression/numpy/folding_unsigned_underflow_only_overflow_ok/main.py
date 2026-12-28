import numpy as np

# --unsigned-underflow-check is the below-zero half only: wrapping above the
# maximum is not reported.
x = np.add(255, 1, dtype=np.uint8)
assert x == 0
