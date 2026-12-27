import collections
from collections import Counter

c = collections.Counter()
for x in (1, 2, 1):
    c[x] += 1
assert c[1] == 2 and c[2] == 1

w = Counter()
for s in ("a", "b", "a"):
    w[s] += 1
assert w["a"] == 2

n = 0
for v in (1, "a"):
    n += 1
assert n == 2
