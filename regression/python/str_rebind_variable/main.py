short = "a"
long = "bc"
name = short
assert len(name) == 1
stored = [(name, 1)]
name = long
assert len(name) == 2
stored.append((name, 2))
name = short
assert name == "a"
assert stored[0][0] == "a" and stored[1][0] == "bc"
