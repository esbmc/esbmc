# xs[i] of a list, at and next to both ends.
def raises(xs: list[int], i: int) -> bool:
    try:
        x = xs[i]
    except IndexError:
        return True
    return False


i: int = nondet_int()
__ESBMC_assume(i >= -5 and i <= 4)
assert raises([7, 8, 9], i) == (i < -3 or i > 2)
j: int = nondet_int()
__ESBMC_assume(j == -3 or j == 0)
assert [7, 8, 9][j] == 7
