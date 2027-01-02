c = nondet_bool()
if c:
    a = [1] + [2]
    assert 3 in a
