xs = []
if nondet_bool():
    xs.append(1)
else:
    xs.append([2])
assert not isinstance(xs[0], list)
