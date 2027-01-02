from mod import M
import numpy as np

m = M()
m.w = np.array([1.0, 2.0])
assert m.get(1) == 1.0
