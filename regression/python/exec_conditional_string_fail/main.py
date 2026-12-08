x = nondet_int()
code = "a = x + 1" if x > 0 else "a = x - 1"
exec(code)
assert a == x + 1
