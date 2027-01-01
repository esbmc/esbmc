import random
import to_import

if random.randint(0, 1) == 1:
    a = to_import.A()
    assert a.b == "hi"
else:
    a = to_import.A(3)
    assert a.b == 4
