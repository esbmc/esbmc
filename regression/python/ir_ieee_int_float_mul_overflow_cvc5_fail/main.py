def positive(n: int, x: float) -> bool:
    return n > 100 and n * x > 0.0


a = 2**400
assert positive(a * a * a, 1.0)
