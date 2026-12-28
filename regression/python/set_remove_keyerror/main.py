s = {1, 2}
try:
    s.remove(7)
except KeyError:
    pass
try:
    s.remove(8)
except LookupError:
    pass
s.remove(1.0)
assert s == {2}
