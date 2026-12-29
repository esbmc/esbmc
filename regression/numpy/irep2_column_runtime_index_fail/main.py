import numpy as np

i: int = nondet_int()
__ESBMC_assume(i >= -3 and i <= 3)
a = np.array([[None, None, None], [None, None, None]])[:, i]
