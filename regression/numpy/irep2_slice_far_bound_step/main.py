import numpy as np

a = np.array([1, 2, 3, 4])
i: int = nondet_int()
k: int = nondet_int()
# In 32 bits both bounds would be -3.
__ESBMC_assume(i == -2**32 - 3 or i == -3)
__ESBMC_assume(k == 1 or k == 2)
v = a[i::k]
assert v[0] == (2 if i == -3 else 1)
