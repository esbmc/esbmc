c = False
xs = [1, [2]]
if c:
    xs = [[3], 4]
assert not (xs[0] == 1)
