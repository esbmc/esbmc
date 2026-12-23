x: int = nondet_int()
y: float = nondet_float()
if x == 2 and y == 2.0:
    assert (1, x) != (True, y)
