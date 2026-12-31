import numpy as np

i: int = nondet_int()
__ESBMC_assume(i >= -4 and i <= 2)
raised: bool = False
try:
    a = np.array([[None, None, None], [None, None, None]])[:, i]
except IndexError:
    raised = True
assert not raised
