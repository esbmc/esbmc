groups = {}
groups.setdefault('b', []).append(3)
assert groups['b'] != [3]
