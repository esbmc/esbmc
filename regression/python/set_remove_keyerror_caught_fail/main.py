s = set([1, 2])
caught = False
try:
    s.remove(7)
except KeyError:
    caught = True
assert not caught
