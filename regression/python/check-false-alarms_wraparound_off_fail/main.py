# ESBMC's 64-bit int wraps around here, Python's int does not (#8892).
x: int = nondet_int()
assert x * x >= 0
