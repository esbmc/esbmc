# A bound outside 32 bits selects the same slice as len(s) or 0 (#12710).
def find_from(s: str, k: int) -> int:
    return s.find("a", k)


s = "abc"
assert s.find("a", 2**32) == -1
assert s.rfind("a", 2**32) == -1
assert s.find("c", 0, 2**32 + 2) == 2
assert s.rfind("c", 0, 2**32 + 2) == 2
assert s.find("c", 0, -2**31) == -1
assert s.find("a", -2**40) == 0
assert s.find("b", 1, 3) == 1
assert s.find("c", -1) == 2
assert find_from(s, 2**32) == -1
assert find_from(s, -2**33) == 0

try:
    s.index("a", 2**32)
    found = True
except ValueError:
    found = False
assert not found
