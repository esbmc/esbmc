import math
import numpy as np

x = nondet_float()

kinds = 0
if np.isnan(x):
    assert x != x
    kinds += 1
if np.isinf(x):
    assert x == math.inf or x == -math.inf
    kinds += 1
if np.isfinite(x):
    assert -math.inf < x < math.inf
    kinds += 1
assert kinds == 1
