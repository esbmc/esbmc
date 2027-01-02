def smallest(a: int, n: int) -> float:
    best = float('inf')
    for i in range(a, n):
        if i < best:
            best = i
    return best


x: int = nondet_int()
y: int = nondet_int()
__ESBMC_assume(x < y and y < x + 3)
assert smallest(x, y) == x
