# max() converts both operands to a signed type of the wider width, so 60000
# wraps to a negative number.
import numpy as np

a = np.array([1], dtype=np.uint8)
b = np.array([60000], dtype=np.uint16)
assert max(a[0], b[0]) != 60000
