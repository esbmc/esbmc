# A real bug: a discount above 100 percent makes the price negative.
def discount(price: int, percent: int) -> int:
    return price - price * percent // 100


price: int = nondet_int()
percent: int = nondet_int()
__ESBMC_assume(price > 0 and price <= 1000)
__ESBMC_assume(percent >= 0 and percent <= 150)
assert discount(price, percent) >= 0, "negative price"
