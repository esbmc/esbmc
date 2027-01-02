# t[i] of a tuple, at and next to both ends.
def raises(i: int) -> bool:
    t = (7, 8, 9)
    try:
        c = t[i]
    except IndexError:
        return True
    return False


i: int = nondet_int()
__ESBMC_assume(i >= -5 and i <= 4)
assert raises(i) == (i < -3 or i > 2)
j: int = nondet_int()
__ESBMC_assume(j == -3 or j == 0)
assert (7, 8, 9)[j] == 7
