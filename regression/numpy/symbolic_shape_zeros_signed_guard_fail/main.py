import numpy as np

n = nondet_int()
__ESBMC_assume(n >= -2 and n <= 3)
a = np.zeros(n)
