# The end 2**32 + 2 is past len(s), so "c" is found at 2 (#12710).
s = "abc"
assert s.find("a", 2**32) == -1
assert s.find("c", 0, 2**32 + 2) == -1
