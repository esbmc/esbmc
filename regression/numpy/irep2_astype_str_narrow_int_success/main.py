import numpy as np

a = np.array([1, -2], dtype=np.int32)
s = a.astype(str)
assert s[0] == "1"
assert s[1] == "-2"
