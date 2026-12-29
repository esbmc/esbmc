import to_import

x = to_import.A()
y = to_import.A(1)
b = y.b
assert isinstance(b, int)
assert isinstance(x.b, str)
assert b + 1 == 3
