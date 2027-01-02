# As irep2_tuple_bytes_index, with the wrong value.
i: int = nondet_int()
__ESBMC_assume(i >= 0 and i < 3)
t = (b"ab", b"cde", b"f")
p = t[i]
if i == 0:
    assert p[0] != 97
