# The same function with the percentage bounded: there is nothing to replay.
def discount(price: int, percent: int) -> int:
    return price - price * percent // 100


price: int = nondet_int()
percent: int = nondet_int()
__ESBMC_assume(price > 0 and price <= 1000)
__ESBMC_assume(percent >= 0 and percent <= 100)
assert discount(price, percent) >= 0, "negative price"
