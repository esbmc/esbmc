# The members are arrays of different lengths. Only the first is checked here.
i: int = nondet_int()
__ESBMC_assume(i >= 0 and i < 3)
t = (b"ab", b"cde", b"f")
p = t[i]
if i == 0:
    assert p[0] == 97
