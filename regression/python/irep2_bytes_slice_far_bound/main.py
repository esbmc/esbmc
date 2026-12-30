i: int = nondet_int()
# In 32 bits both bounds would be -3.
__ESBMC_assume(i == -2**32 - 3 or i == -3)
b = b"abcd"
t = b[i:]
assert t[0] == (98 if i == -3 else 97)
