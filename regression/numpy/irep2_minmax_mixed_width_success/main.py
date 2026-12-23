import numpy as np

a = np.array([3], dtype=np.int8)
b = np.array([-300], dtype=np.int32)
assert min(a[0], b[0]) == -300
assert min(b[0], a[0]) == -300
assert max(a[0], b[0]) == 3
