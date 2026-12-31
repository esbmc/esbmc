import random
import to_import

if random.randint(0, 1) == 1:
    a = to_import.A()
    b = a.b
    assert b == "hi"
else:
    n = random.randint(0, 100)
    a = to_import.A(n)
    b = a.b
    assert b == n + 1
assert isinstance(a, to_import.A)
