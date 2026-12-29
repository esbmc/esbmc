import to_import
from to_import import A

x = to_import.A(5)
y = to_import.A()
assert x.b + 1 == 6
assert y.b + "!" == "Hello!"
assert A(2).b == 2
