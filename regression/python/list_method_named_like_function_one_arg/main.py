def put(a, v):
    return a.put(v)


ok = False
try:
    put([1, 2, 3], 5)
except AttributeError:
    ok = True
assert ok
