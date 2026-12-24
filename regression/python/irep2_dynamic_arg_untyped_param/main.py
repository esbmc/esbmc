def is_one(v):
    return v == 1


if nondet_bool():
    x = 1
else:
    x = "ab"
assert is_one(x) == (x == 1)
