import random

x = None if random.random() < 0.5 else "a"
y = None if random.random() < 0.5 else "ab"
if x is None:
    assert x != "a"
    assert not (x == "")
    assert "a" != x
else:
    assert x == "a"
if x is None and y is None:
    assert x == y
if y is not None:
    assert x != y
