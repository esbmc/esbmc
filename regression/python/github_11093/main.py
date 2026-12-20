def smallest(n: int) -> float:
    best = float('inf')
    for i in range(n):
        if i < best:
            best = i
    return best


x: int = nondet_int()
__ESBMC_assume(x > 0 and x < 5)
assert smallest(x) == 0
