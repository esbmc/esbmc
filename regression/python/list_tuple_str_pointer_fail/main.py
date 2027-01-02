names = ["a", "bc"]
pairs = [(name, 1) for name in names]
assert ("bc", 1) not in pairs
