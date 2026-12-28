# Past the end of s, or past end, not even an empty needle is found.
s = "abc"
assert s.find("", 5) == -1
assert s.rfind("", 5) == -1
assert s.count("", 5) == 0
assert s.count("", 2, 1) == 0
assert s.find("", 3) == 3
assert s.count("", 1) == 3
try:
    s.index("", 5)
    assert False
except ValueError:
    pass
