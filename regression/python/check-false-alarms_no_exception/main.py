# An unwinding assertion belongs to ESBMC's bound, so no run can repeat it.
n: int = nondet_int()
__ESBMC_assume(n > 0 and n < 10)
while n > 0:
    n -= 1
assert n == 0
