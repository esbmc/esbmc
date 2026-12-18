c = nondet_bool()
i = 0 if c else 4
x = i * 1.5
if not c:
    assert x == 6.5
