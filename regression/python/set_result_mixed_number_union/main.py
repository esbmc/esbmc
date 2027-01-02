a = {1} | {2.0}
b = {2} | {5.0}
assert a & b == {2}
assert a | b == {1, 2, 5}
