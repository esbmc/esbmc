a = nondet_int()
b = nondet_int()
if a > 0 and a < 100 and b > 0 and b < 100:
    r = a / b
    assert r > 1.0
