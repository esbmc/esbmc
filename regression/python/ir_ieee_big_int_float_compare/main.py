x = nondet_int()
if x == 2**53 + 1:
    assert float(x) == 9007199254740992.0
    assert float(x) != x
y = nondet_int()
if y == 2**70 + 1:
    assert float(y) > 1.0e21 and float(y) < 1.2e21
