x: float = nondet_float()
y = x + 1.0
assert y >= x or y != y
z = x - 1.0
assert z <= x or z != z
