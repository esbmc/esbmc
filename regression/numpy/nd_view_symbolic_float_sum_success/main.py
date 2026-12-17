import numpy as np

a = np.array([1.5, 2.5, 3.25, 4.0, 5.5])
st = nondet_int()
__ESBMC_assume(st == 2)
s = a[::st]
assert np.sum(s) == 10.25
