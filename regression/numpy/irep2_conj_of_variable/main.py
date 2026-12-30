import numpy as np

z = complex(nondet_float(), 2.0)
__ESBMC_assume(z.real == 1.0)
w = np.conj(z)
assert w.real == 1.0 and w.imag == -2.0
