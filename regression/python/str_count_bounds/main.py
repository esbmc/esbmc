s = "abcb"
assert s.count("b", None) == 2
assert s.count("b", 0, None) == 2
assert s.count("b", None, 3) == 1
assert s.count("b", 2) == 1
