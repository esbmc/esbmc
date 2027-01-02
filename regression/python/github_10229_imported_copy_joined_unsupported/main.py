import to_import

if nondet_bool():
    a = to_import.A()
else:
    a = to_import.A(1)
b = a.b
assert isinstance(b, str) or b == 2
