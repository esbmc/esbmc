x: int = nondet_int()
y: int = nondet_int()
m = max((x, 1), (y, 2))
assert m[0] >= x and m[0] >= y
assert m[1] == (1 if x > y else 2)
