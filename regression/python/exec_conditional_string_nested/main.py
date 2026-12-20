x = nondet_int()
code = "a = 1" if x > 0 else ("a = 2" if x < 0 else "a = 3")
exec(code)
if x > 0:
    assert a == 1
elif x < 0:
    assert a == 2
else:
    assert a == 3
