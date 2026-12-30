from collections import Counter

c = Counter()
for x in {"a", "b"}:
    c[x] += 1
assert c["b"] == 2
