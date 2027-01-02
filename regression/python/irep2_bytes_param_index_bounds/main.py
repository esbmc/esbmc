# b[i] of a bytes parameter, at and next to both ends.
def raises(b: bytes, i: int) -> bool:
    try:
        c = b[i]
    except IndexError:
        return True
    return False


def at(b: bytes, i: int) -> int:
    return b[i]


i: int = nondet_int()
__ESBMC_assume(i >= -5 and i <= 4)
assert raises(b"abc", i) == (i < -3 or i > 2)
j: int = nondet_int()
__ESBMC_assume(j == -3 or j == 0)
assert at(b"abc", j) == 97
