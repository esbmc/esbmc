a = None
try:
    raise ValueError("x")
except ValueError as e:
    a = e
assert isinstance(a, ValueError)
