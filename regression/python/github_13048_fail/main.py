from collections import defaultdict

a = b = defaultdict(int)
b["x"] += 1
assert a["x"] == 2
