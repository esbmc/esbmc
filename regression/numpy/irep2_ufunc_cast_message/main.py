import numpy as np

floats = np.array([1.0, 2.0])
integers = np.array([1, 2])
unsigned = np.array([0, 0], dtype=np.uint8)
booleans = np.array([True, False])
try:
    np.add(floats, floats, out=unsigned)
except TypeError:
    pass
try:
    np.add(integers, integers, out=booleans)
except TypeError:
    pass
