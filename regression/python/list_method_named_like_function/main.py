def put(a, ind, v):
    return a.put(ind, v)


ok = False
try:
    put([1, 2, 3], [0, 2], 5)
except AttributeError:
    ok = True
assert ok
