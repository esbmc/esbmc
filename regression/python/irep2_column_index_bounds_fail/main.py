import numpy as np


# A runtime column of an array of objects, at and next to both ends.
i: int = nondet_int()
__ESBMC_assume(i >= -5 and i <= 4)
raised = False
try:
    column = np.array([[None, None, None], [None, None, None]])[:, i]
except IndexError:
    raised = True
assert raised == (i < -3 or i > 3)
