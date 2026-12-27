# #12707: dict == compares int, bool and float values by value.
a = {1: True}
b = {1: 1}
assert a == b
c = {"k": 1.0, 2: False}
assert c == {2: 0, "k": True}
