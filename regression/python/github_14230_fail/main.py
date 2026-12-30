c = False
xs = [1, [2]]
if c:
    xs.pop(0)
assert not (xs[0] == 1)
