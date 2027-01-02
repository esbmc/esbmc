import numpy as np


# v[i] of a strided view, at and next to both ends.
def raises(i: int) -> bool:
    a = np.array([7, 8, 9, 10, 11])
    v = a[::2]
    try:
        c = v[i]
    except IndexError:
        return True
    return False


i: int = nondet_int()
__ESBMC_assume(i >= -5 and i <= 4)
assert raises(i) == (i < -3 or i > 3)
a = np.array([7, 8, 9, 10, 11])
v = a[::2]
j: int = nondet_int()
__ESBMC_assume(j == -3 or j == 0)
assert v[j] == 7
