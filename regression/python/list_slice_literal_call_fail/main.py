# The slice must not run the calls in the list literal again.
d = {"a": [1, 2]}
xs = [d.pop("a"), [3]]
ys = xs[0:2]
assert ys[0][1] == 3
