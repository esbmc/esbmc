from collections import Counter

empty = Counter()
assert len(empty) == 0
c = Counter(["x", "y", "x"])
assert len(c) == 2
