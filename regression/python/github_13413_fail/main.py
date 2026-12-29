from collections import defaultdict

d = defaultdict(int)
x = d["k"]
assert x == 0
assert x == 1
