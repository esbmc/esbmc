x = nondet_int()
if x >= 2**70 + 1 and x <= 2**70 + 1:
    assert float(x) == x
