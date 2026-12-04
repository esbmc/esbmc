a = None
try:
    raise ValueError("x")
except ValueError as e:
    a = e
assert a is None
