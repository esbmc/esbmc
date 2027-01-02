import numpy as np

x = nondet_float()
assert np.isfinite(x) or np.isinf(x)
