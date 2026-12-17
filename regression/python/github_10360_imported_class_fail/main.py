import to_import

x = to_import.A(5)
y = to_import.A()
assert y.b == "Hello"
assert x.b == 6
