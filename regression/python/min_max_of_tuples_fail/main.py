x: int = nondet_int()
y: int = nondet_int()
m = max((x, 1), (y, 2))
assert m[1] == 2
