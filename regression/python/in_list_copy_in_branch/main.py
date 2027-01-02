c = nondet_bool()
if c:
    a = [1] + [2]
    assert 2 in a
    b = list(['x', 'y'])
    assert 'y' in b and 'z' not in b
