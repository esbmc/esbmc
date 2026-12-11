x = nondet_int()
if x >= 2**70 + 1 and x <= 2**70 + 1:
    assert float(x) == 1180591620717411303424.0
    assert float(x) != x
