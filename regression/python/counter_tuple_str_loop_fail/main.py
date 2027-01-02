import collections
w = collections.Counter()
for s in ("a", "b", "a"):
    w[s] += 1
assert w["a"] == 1
