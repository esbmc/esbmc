a: int = nondet_int()
b: int = nondet_int()
if 2**60 < b and b < a and a < 2**62:
    assert a / b >= 1.0
    assert a / b <= 4.0
    assert a / a == 1.0
if a == 0 and b < 0:
    assert a / b == 0.0
